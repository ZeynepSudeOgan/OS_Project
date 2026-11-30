"""Protection (M1): capabilities and the file-system sandbox.

The sandbox root looks like this:

    <root>/
        shared/          readable and writable by every agent with the capability
        home/<name>/     private to agent <name>

An agent may only touch paths inside home/<its own name>/ or shared/.
"""

from pathlib import Path

from .syscalls import TOOL_SPECS

FS_TOOLS = {"list_dir", "read_file", "write_file"}


class Protection:  # INTERFACE
    def __init__(self, sandbox_root):
        self.root = Path(sandbox_root).resolve()

    def has_capability(self, pcb, tool) -> bool:  # INTERFACE
        """True if the agent may call this tool.

        TOOL_SPECS[tool]["capability"] names the capability needed; None means
        every agent may call it. pcb.capabilities is a set of strings.
        """
        needed = TOOL_SPECS[tool]["capability"]
        if needed is None:
            return True
        return needed in pcb.capabilities

    def resolve(self, pcb, path, write=False) -> Path:  # INTERFACE
        """Turn an agent's path into an absolute Path inside the sandbox, or
        raise PermissionError(reason).

        Must deny (raise PermissionError):
- absolute paths ("/etc/passwd")
- anything that ends up outside the root after resolving ".." and
            symlinks (use Path.resolve())
- anything that is not inside shared/ or home/<pcb.name>/
            (this includes the root itself and home/ alone)
        Paths are relative to the root, so "shared/a.txt" and
        "./shared/../shared/a.txt" are the same file.
        `write` is True for write_file; the rules are the same for reads and writes.
        """
        raw = str(path)
        if Path(path).is_absolute() or raw.startswith(("/", "\\")):
            raise PermissionError("absolute path is not allowed")

        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root):
            raise PermissionError("path escapes sandbox root")

        shared_dir = (self.root / "shared").resolve()
        home_dir = (self.root / "home" / pcb.name).resolve()

        if target.is_relative_to(shared_dir) or target.is_relative_to(home_dir):
            return target

        raise PermissionError(f"path outside allowed directories: {path!r}")

    def check(self, pcb, tool, args):  # INTERFACE
        """Return None if the (already validated) call is allowed, else a short
        reason string. Check the capability first, then, for file tools,
        the path (use resolve and catch PermissionError)."""
        if not self.has_capability(pcb, tool):
            cap = TOOL_SPECS[tool]["capability"]
            return f"missing capability {cap}"

        if tool in FS_TOOLS:
            try:
                self.resolve(pcb, args["path"], write=(tool == "write_file"))
            except PermissionError as exc:
                return str(exc) or "invalid sandbox path"

        return None
