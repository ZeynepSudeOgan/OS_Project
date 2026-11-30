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


def test_resolve_denies_symlink_escaping_sandbox(tmp_path):
    root = make_sandbox(tmp_path, agent_name="alice")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    link_path = root / "home" / "alice" / "leak.txt"
    try:
        link_path.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this OS")

    prot = Protection(root)
    pcb = make_pcb(name="alice")

    with pytest.raises(PermissionError):
        prot.resolve(pcb, "home/alice/leak.txt")


def test_protection_capability_and_check():
    root_dummy = Path(".")
    prot = Protection(root_dummy)

    fs_cap = syscalls.TOOL_SPECS["read_file"]["capability"]
    no_cap_pcb = make_pcb(name="alice", capabilities=set())
    ok_pcb = make_pcb(name="alice", capabilities={fs_cap} if fs_cap else set())

    if fs_cap:
        assert prot.has_capability(no_cap_pcb, "read_file") is False
        assert prot.check(no_cap_pcb, "read_file", {"path": "shared/readme.txt"}) is not None

    assert prot.has_capability(ok_pcb, "read_file") is True


def test_validate_call_rejects_bool_as_int_and_missing_args():
    int_tool = None
    int_param = None
    for tool_name, spec in syscalls.TOOL_SPECS.items():
        for param_name, expected_type in spec.get("params", {}).items():
            if expected_type is int:
                int_tool = tool_name
                int_param = param_name
                break
        if int_tool:
            break

    if int_tool and int_param:
        err = syscalls.validate_call(int_tool, {int_param: True})
        assert isinstance(err, str) and err.startswith("malformed:")

    first_tool = next(iter(syscalls.TOOL_SPECS))
    err_missing = syscalls.validate_call(first_tool, {})
    assert isinstance(err_missing, str) and err_missing.startswith("malformed:")

    err_tool = syscalls.validate_call(123, {})
    assert isinstance(err_tool, str) and err_tool.startswith("malformed:")


def test_dispatch_unknown_tool_raises_or_denies(tmp_path):
    root = make_sandbox(tmp_path, agent_name="alice")
    prot = Protection(root)
    pcb = make_pcb(name="alice", capabilities=set())

    with pytest.raises(Exception):
        syscalls.dispatch(pcb, "nonexistent_tool_xyz", {}, prot)