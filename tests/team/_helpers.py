"""Shared helpers for the tests. Latency is fixed at 100 ms per call unless a
test says otherwise, so every time in these tests can be worked out by hand."""

import json


def make_kernel(tmp_path, scripts, scheduler="fcfs", quantum=2, latency=(100, 100), seed=0, **kw):
    from agentos.kernel import Kernel, make_scheduler
    from agentos.llm import ScriptedLLM
    llm = ScriptedLLM(scripts, seed=seed, latency_ms=latency)
    return Kernel(llm, make_scheduler(scheduler, quantum), sandbox_root=tmp_path, quiet=True, **kw)


def rd(p):
    return {"tool": "read_file", "args": {"path": p}}


def ls(p):
    return {"tool": "list_dir", "args": {"path": p}}


def wr(p, c):
    return {"tool": "write_file", "args": {"path": p, "content": c}}


def send(to, t):
    return {"tool": "send", "args": {"to": to, "text": t}}


RECV = {"tool": "recv", "args": {}}


def acq(n):
    return {"tool": "acquire", "args": {"name": n}}


def rel(n):
    return {"tool": "release", "args": {"name": n}}


def recall(k):
    return {"tool": "recall", "args": {"k": k}}


def txt(t="done"):
    return {"text": t}


def tool_results(pcb):
    """All tool-result payloads in an agent's context, oldest first."""
    return [json.loads(m["content"]) for m in pcb.messages if m["role"] == "tool"]


def events(kernel, kind, agent=None):
    return [e for e in kernel.events if e["event"] == kind and (agent is None or e.get("agent") == agent)]


def dispatch_order(kernel):
    return [e["agent"] for e in kernel.events if e["event"] == "DISPATCH"]


def by_name(kernel, name):
    return kernel.find(name)
