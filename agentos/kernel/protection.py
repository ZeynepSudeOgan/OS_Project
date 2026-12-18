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
        needed = TOOL_SPECS[tool]["capability"]
        if needed is None:
            return True
        return needed in pcb.capabilities

    def resolve(self, pcb, path, write=False) -> Path:  # INTERFACE
        agent_name = getattr(pcb, "name", "")
        if (
            not isinstance(agent_name, str)
            or not agent_name
            or any(sep in agent_name for sep in ("/", "\\"))
            or ".." in agent_name
        ):
            raise PermissionError("invalid agent name")

        raw = str(path)
        p = Path(path)
        if p.is_absolute() or p.drive or raw.startswith(("/", "\\")):
            raise PermissionError("absolute path is not allowed")

        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root):
            raise PermissionError("path escapes sandbox root")

        shared_dir = (self.root / "shared").resolve()
        home_dir = (self.root / "home" / agent_name).resolve()

        if target.is_relative_to(shared_dir) or target.is_relative_to(home_dir):
            return target

        raise PermissionError(f"path outside allowed directories: {path!r}")

    def check(self, pcb, tool, args):  # INTERFACE
        if not self.has_capability(pcb, tool):
            cap = TOOL_SPECS[tool]["capability"]
            return f"missing capability {cap}"

        if tool in FS_TOOLS:
            try:
                self.resolve(pcb, args["path"], write=(tool == "write_file"))
            except PermissionError as exc:
                return str(exc) or "invalid sandbox path"

        return None
