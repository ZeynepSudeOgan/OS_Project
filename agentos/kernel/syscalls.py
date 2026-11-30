"""System calls (M1).

Every tool call an agent makes arrives here. Your job:
  1. validate it (validate_call),
  2. check protection (kernel.protection.check),
  3. route it to the right service and return Ok, Err or Block.

The kernel's main loop (kernel.py) turns your return value into the message
the agent sees next, and handles blocking, the malformed streak and logging
of ordinary calls.
"""

from dataclasses import dataclass

# ---------------------------------------------------------------- GIVEN

TOOL_SPECS = {  # INTERFACE
    "list_dir":   {"params": {"path": str}, "capability": "fs.read",
                   "description": "List the names in a directory."},
    "read_file":  {"params": {"path": str}, "capability": "fs.read",
                   "description": "Read a text file (first 2000 characters)."},
    "write_file": {"params": {"path": str, "content": str}, "capability": "fs.write",
                   "description": "Create or overwrite a text file."},
    "send":       {"params": {"to": str, "text": str}, "capability": "ipc",
                   "description": "Send a message to another agent's mailbox."},
    "recv":       {"params": {}, "capability": "ipc",
                   "description": "Take the oldest message from your mailbox; waits if it is empty."},
    "acquire":    {"params": {"name": str}, "capability": "lock",
                   "description": "Acquire a named lock; waits while another agent holds it."},
    "release":    {"params": {"name": str}, "capability": "lock",
                   "description": "Release a named lock you hold."},
    "recall":     {"params": {"k": int}, "capability": None,
                   "description": "Bring your k most recently evicted messages back into context."},
}

READ_LIMIT = 2000


@dataclass
class Ok:  # INTERFACE
    value: object


@dataclass
class Err:  # INTERFACE
    error: str   # malformed: ... | denied: ... | not_found | mailbox_full | ...


@dataclass
class Block:  # INTERFACE
    on: str      # "recv" or "lock:<name>"


class FileService:
    """File operations on already-checked paths (GIVEN)."""

    def __init__(self, protection):
        self.protection = protection

    def list_dir(self, pcb, path):
        p = self.protection.resolve(pcb, path)
        if not p.is_dir():
            return Err("not_found")
        return Ok(sorted(c.name for c in p.iterdir()))

    def read_file(self, pcb, path):
        p = self.protection.resolve(pcb, path)
        if not p.is_file():
            return Err("not_found")
        return Ok(p.read_text(errors="replace")[:READ_LIMIT])

    def write_file(self, pcb, path, content):
        p = self.protection.resolve(pcb, path, write=True)
        if p.is_dir():
            return Err("is_a_directory")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return Ok({"written": len(content)})


# ---------------------------------------------------------------- M1: YOUR CODE


def validate_call(tool, args):  # INTERFACE
    """Return None if the call is well formed, else an error string that
    starts with "malformed:".

    Well formed means:
- tool is a str and a key of TOOL_SPECS
- args is a dict whose keys are exactly the tool's params (no missing, no extra)
- every value has the declared type; bool does NOT count as int
    """
    if not isinstance(tool, str) or tool not in TOOL_SPECS:
        return f"malformed: unknown tool {tool!r}"

    if not isinstance(args, dict):
        return "malformed: args must be a dict"

    expected_params = TOOL_SPECS[tool]["params"]
    if set(args.keys()) != set(expected_params.keys()):
        missing = sorted(set(expected_params.keys()) - set(args.keys()))
        extra = sorted(set(args.keys()) - set(expected_params.keys()))
        return f"malformed: invalid keys (missing={missing}, extra={extra})"

    for param_name, expected_type in expected_params.items():
        val = args[param_name]
        if expected_type is int and isinstance(val, bool):
            return f"malformed: argument '{param_name}' expected int, got bool"
        if not isinstance(val, expected_type):
            return (
                f"malformed: argument '{param_name}' expected "
                f"{expected_type.__name__}, got {type(val).__name__}"
            )

    return None


class SyscallTable:  # INTERFACE
    def __init__(self, kernel):
        self.kernel = kernel

    def dispatch(self, pcb, tool, args):  # INTERFACE
        """Handle one tool call and return Ok(value), Err(message) or Block(on).

        Order:
1. validate_call -> Err(<its message>) if malformed
2. self.kernel.protection.check(pcb, tool, args) -> if it returns a
             reason: increase pcb.denied, log it with
             self.kernel.log("DENIED", pcb, tool=tool, reason=reason)
             and return Err("denied: " + reason)
3. route:
             list_dir / read_file / write_file -> self.kernel.fs
             send / recv / acquire / release   -> self.kernel.ipc
             recall                            -> self.kernel.memory.recall(pcb, k, self.kernel)
        """
        err = validate_call(tool, args)
        if err is not None:
            return Err(err)

        reason = self.kernel.protection.check(pcb, tool, args)
        if reason:
            pcb.denied += 1
            self.kernel.log("DENIED", pcb, tool=tool, reason=reason)
            return Err("denied: " + reason)

        if tool == "list_dir":
            return self.kernel.fs.list_dir(pcb, args["path"])
        if tool == "read_file":
            return self.kernel.fs.read_file(pcb, args["path"])
        if tool == "write_file":
            return self.kernel.fs.write_file(pcb, args["path"], args["content"])
        if tool == "send":
            return self.kernel.ipc.send(pcb, args["to"], args["text"])
        if tool == "recv":
            return self.kernel.ipc.recv(pcb)
        if tool == "acquire":
            return self.kernel.ipc.acquire(pcb, args["name"])
        if tool == "release":
            return self.kernel.ipc.release(pcb, args["name"])
        if tool == "recall":
            return self.kernel.memory.recall(pcb, args["k"], self.kernel)

        return Err(f"malformed: unhandled tool {tool!r}")