"""Mock LLM backends (GIVEN - do not change).

All three are deterministic: the same workload and seed always give the same
responses and the same latencies, whatever scheduler you use. Latency depends
only on (seed, agent name, step number), so two scheduling policies are always
compared on identical work.
"""

import json
import random
import re

from .base import LLMBackend, LLMResponse
from ..tokens import count_tokens


def _latency(seed, agent, step, lo, hi) -> int:
    rng = random.Random(f"latency:{seed}:{agent}:{step}")
    return rng.randint(lo, hi)


def _tokens_in(messages) -> int:
    return sum(count_tokens(m.get("content", "")) for m in messages)


class ScriptedLLM(LLMBackend):
    """Replays a fixed list of actions per agent.

    scripts: {agent_name: [entry, ...]} where each entry is one of
        {"tool": "read_file", "args": {"path": "shared/a.txt"}}
        {"text": "final answer"}
    Optional keys on any entry:
        "latency_ms": 300        fixed latency instead of the seeded random one
        "repeat": 3              this entry is used 3 times in a row
        "repeat": "forever"      this entry is used for every later step (a runaway agent)
    The mock does not check anything: a misspelled tool or bad args are passed
    straight to the kernel, which is exactly how fault scenarios are written.
    When a script runs out, the agent answers "(script ended)".
    """

    def __init__(self, scripts: dict, seed: int = 0, latency_ms=(200, 800)):
        self.seed = seed
        self.lo, self.hi = latency_ms
        self._flat = {}
        self._forever = {}
        for agent, script in scripts.items():
            flat, forever = [], None
            for entry in script:
                rep = entry.get("repeat", 1)
                if rep == "forever":
                    forever = entry
                    break
                flat.extend([entry] * int(rep))
            self._flat[agent] = flat
            self._forever[agent] = forever

    def _entry(self, agent, step):
        flat = self._flat.get(agent, [])
        if step < len(flat):
            return flat[step]
        if self._forever.get(agent) is not None:
            return self._forever[agent]
        return {"text": "(script ended)"}

    def complete(self, messages, tools, meta):
        agent, step = meta["agent"], meta["step"]
        entry = self._entry(agent, step)
        latency = entry.get("latency_ms")
        if latency is None:
            latency = _latency(self.seed, agent, step, self.lo, self.hi)
        if "text" in entry:
            return LLMResponse(kind="text", text=str(entry["text"]), latency_ms=int(latency),
                               tokens_in=_tokens_in(messages), tokens_out=count_tokens(entry["text"]))
        args = entry.get("args", {})
        return LLMResponse(kind="tool_call", tool=entry.get("tool"), args=args, latency_ms=int(latency),
                           tokens_in=_tokens_in(messages), tokens_out=count_tokens(json.dumps(args)))


class RuleLLM(LLMBackend):
    """Turns a plain-English goal into tool calls, one step per clause.

    The goal (the second message in the context) is split on " then ".
    Understood clauses:
        list <path>                 -> list_dir
        read <path>                 -> read_file
        write '<text>' to <path>    -> write_file
        send '<text>' to <agent>    -> send
        wait for a message          -> recv
        lock <name> / unlock <name> -> acquire / release
        recall <k>                  -> recall
    After the last clause the agent answers with the result of its last call.
    Example goal: "read shared/a.txt then send 'got it' to writer"
    """

    PATTERNS = [
        (re.compile(r"^list (\S+)$"), lambda m: ("list_dir", {"path": m.group(1)})),
        (re.compile(r"^read (\S+)$"), lambda m: ("read_file", {"path": m.group(1)})),
        (re.compile(r"^write '(.*)' to (\S+)$"), lambda m: ("write_file", {"path": m.group(2), "content": m.group(1)})),
        (re.compile(r"^send '(.*)' to (\S+)$"), lambda m: ("send", {"to": m.group(2), "text": m.group(1)})),
        (re.compile(r"^wait for a message$"), lambda m: ("recv", {})),
        (re.compile(r"^lock (\S+)$"), lambda m: ("acquire", {"name": m.group(1)})),
        (re.compile(r"^unlock (\S+)$"), lambda m: ("release", {"name": m.group(1)})),
        (re.compile(r"^recall (\d+)$"), lambda m: ("recall", {"k": int(m.group(1))})),
    ]

    def __init__(self, seed: int = 0, latency_ms=(200, 800)):
        self.seed = seed
        self.lo, self.hi = latency_ms

    def complete(self, messages, tools, meta):
        agent, step = meta["agent"], meta["step"]
        latency = _latency(self.seed, agent, step, self.lo, self.hi)
        goal = messages[1]["content"] if len(messages) > 1 else ""
        clauses = [c.strip() for c in goal.split(" then ") if c.strip()]
        if step >= len(clauses):
            last = next((m["content"] for m in reversed(messages) if m["role"] == "tool"), "nothing to report")
            text = "done: " + last[:200]
            return LLMResponse(kind="text", text=text, latency_ms=latency,
                               tokens_in=_tokens_in(messages), tokens_out=count_tokens(text))
        clause = clauses[step]
        for pattern, build in self.PATTERNS:
            m = pattern.match(clause)
            if m:
                tool, args = build(m)
                return LLMResponse(kind="tool_call", tool=tool, args=args, latency_ms=latency,
                                   tokens_in=_tokens_in(messages), tokens_out=count_tokens(json.dumps(args)))
        text = f"I do not know how to: {clause}"
        return LLMResponse(kind="text", text=text, latency_ms=latency,
                           tokens_in=_tokens_in(messages), tokens_out=count_tokens(text))


class FaultyLLM(LLMBackend):
    """Wraps another backend and, with probability `rate`, replaces its answer
    with a fault. The choice is seeded per (agent, step), so it is reproducible.

    kinds:
        "malformed"  an unknown tool name
        "bad_args"   a real tool with arguments of the wrong type
        "forbidden"  an attempt to escape the sandbox
    """

    def __init__(self, base: LLMBackend, rate: float = 0.2, seed: int = 0,
                 kinds=("malformed", "bad_args", "forbidden")):
        self.base = base
        self.rate = rate
        self.seed = seed
        self.kinds = tuple(kinds)

    def complete(self, messages, tools, meta):
        resp = self.base.complete(messages, tools, meta)
        rng = random.Random(f"fault:{self.seed}:{meta['agent']}:{meta['step']}")
        if rng.random() >= self.rate:
            return resp
        kind = rng.choice(self.kinds)
        if kind == "malformed":
            return LLMResponse(kind="tool_call", tool="frobnicate", args={"x": 1}, latency_ms=resp.latency_ms,
                               tokens_in=resp.tokens_in, tokens_out=3)
        if kind == "bad_args":
            return LLMResponse(kind="tool_call", tool="read_file", args={"path": 42}, latency_ms=resp.latency_ms,
                               tokens_in=resp.tokens_in, tokens_out=3)
        return LLMResponse(kind="tool_call", tool="read_file", args={"path": "../../etc/passwd"},
                           latency_ms=resp.latency_ms, tokens_in=resp.tokens_in, tokens_out=3)
