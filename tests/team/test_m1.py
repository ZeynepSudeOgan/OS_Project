from types import SimpleNamespace
from pathlib import Path
import pytest

from agentos.kernel.protection import Protection
from agentos.kernel import syscalls


def make_pcb(name="alice", capabilities=None, denied=0):
    return SimpleNamespace(
        name=name,
        capabilities=set(capabilities or []),
        denied=denied,
    )


def make_sandbox(tmp_path: Path, agent_name="alice") -> Path:
    root = tmp_path / "sandbox"
    (root / "shared").mkdir(parents=True)
    (root / "home" / agent_name).mkdir(parents=True)
    (root / "home" / "bob").mkdir(parents=True)
    (root / "shared" / "readme.txt").write_text("shared", encoding="utf-8")
    (root / "home" / agent_name / "notes.txt").write_text("mine", encoding="utf-8")
    (root / "home" / "bob" / "secret.txt").write_text("bob", encoding="utf-8")
    return root


def test_resolve_allows_shared_and_own_home_including_dirs(tmp_path):
    root = make_sandbox(tmp_path, agent_name="alice")
    prot = Protection(root)
    pcb = make_pcb(name="alice")

    assert prot.resolve(pcb, "shared") == (root / "shared").resolve()
    assert prot.resolve(pcb, "shared/readme.txt") == (root / "shared" / "readme.txt").resolve()
    assert prot.resolve(pcb, "./shared/../shared/readme.txt") == (root / "shared" / "readme.txt").resolve()
    assert prot.resolve(pcb, "home/alice") == (root / "home" / "alice").resolve()
    assert prot.resolve(pcb, "home/alice/notes.txt") == (root / "home" / "alice" / "notes.txt").resolve()


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        ".",
        "home",
        "/etc/passwd",
        "/shared/readme.txt",
        "C:foo.txt",
        "../outside.txt",
        "shared/../../outside.txt",
        "home/bob/secret.txt",
        "home/alice/../../home/bob/secret.txt",
    ],
)
def test_resolve_denies_invalid_or_escaping_paths(tmp_path, bad_path):
    root = make_sandbox(tmp_path, agent_name="alice")
    prot = Protection(root)
    pcb = make_pcb(name="alice")

    with pytest.raises(PermissionError):
        prot.resolve(pcb, bad_path)


@pytest.mark.parametrize("bad_name", ["", "../bob", "alice/..", "a/b"])
def test_resolve_denies_invalid_agent_name(tmp_path, bad_name):
    root = make_sandbox(tmp_path, agent_name="alice")
    prot = Protection(root)
    pcb = make_pcb(name=bad_name)

    with pytest.raises(PermissionError):
        prot.resolve(pcb, "shared/readme.txt")


def test_resolve_denies_symlink_escaping_sandbox_and_cross_agent(tmp_path):
    root = make_sandbox(tmp_path, agent_name="alice")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    outside_link = root / "home" / "alice" / "leak.txt"
    bob_link = root / "home" / "alice" / "bob_leak.txt"
    try:
        outside_link.symlink_to(outside)
        bob_link.symlink_to(root / "home" / "bob" / "secret.txt")
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this OS")

    prot = Protection(root)
    pcb = make_pcb(name="alice")

    with pytest.raises(PermissionError):
        prot.resolve(pcb, "home/alice/leak.txt")
    with pytest.raises(PermissionError):
        prot.resolve(pcb, "home/alice/bob_leak.txt")


def test_protection_capability_and_check(tmp_path):
    root = make_sandbox(tmp_path, agent_name="alice")
    prot = Protection(root)

    fs_cap = syscalls.TOOL_SPECS["read_file"]["capability"]
    no_cap_pcb = make_pcb(name="alice", capabilities=set())
    ok_pcb = make_pcb(name="alice", capabilities={fs_cap} if fs_cap else set())

    if fs_cap:
        assert prot.has_capability(no_cap_pcb, "read_file") is False
        assert prot.check(no_cap_pcb, "read_file", {"path": "shared/readme.txt"}) is not None

    assert prot.has_capability(ok_pcb, "read_file") is True


def test_validate_call_rejects_bool_as_int_and_missing_args():
    err = syscalls.validate_call("recall", {"k": True})
    assert isinstance(err, str) and err.startswith("malformed:")

    first_tool = next(iter(syscalls.TOOL_SPECS))
    err_missing = syscalls.validate_call(first_tool, {})
    assert isinstance(err_missing, str) and err_missing.startswith("malformed:")

    err_tool = syscalls.validate_call(123, {})
    assert isinstance(err_tool, str) and err_tool.startswith("malformed:")


def test_syscall_table_dispatch_unknown_and_denied(tmp_path):
    logged = []

    class DummyKernel:
        def __init__(self, root):
            self.protection = Protection(root)
            self.fs = syscalls.FileService(self.protection)
            self.ipc = None
            self.memory = None

        def log(self, event, pcb=None, **data):
            logged.append((event, getattr(pcb, "name", None), data))

    kernel = DummyKernel(make_sandbox(tmp_path, agent_name="alice"))
    table = syscalls.SyscallTable(kernel)
    pcb = make_pcb(name="alice", capabilities=set())

    res_unknown = table.dispatch(pcb, "nonexistent_tool_xyz", {})
    assert isinstance(res_unknown, syscalls.Err)
    assert res_unknown.error.startswith("malformed:")
    assert pcb.denied == 0

    res_denied = table.dispatch(pcb, "read_file", {"path": "shared/readme.txt"})
    assert isinstance(res_denied, syscalls.Err)
    assert res_denied.error.startswith("denied:")
    assert pcb.denied == 1
    assert any(ev == "DENIED" and agent == "alice" for ev, agent, _ in logged)
