"""The kernel main loop (GIVEN - read it carefully, do not change the interface).

One step of an agent:
    1. the scheduler picks an agent              (scheduler.py, M2)
    2. its context is trimmed to fit             (memory.py, M3)
    3. the LLM returns a tool call or an answer  (llm/, given)
    4. the call is validated                     (syscalls.py, M1)
    5. protection is checked                     (protection.py, M1)
    6. the service runs; it may block the agent  (files / ipc.py, M4)
    and the result goes back into the context.

The clock is virtual: it only moves by the LLM latency of each call, so a
run is reproducible and finishes in well under a second.

Modules you have not implemented yet are skipped where the kernel can live
without them (memory trimming, deadlock detection, lock clean-up, metrics),
so you can work on M1 and M2 first. A warning is printed once for each.
"""

import json
import sys
from pathlib import Path

from .process import PCB, State
from .syscalls import TOOL_SPECS, SyscallTable, FileService, Ok, Err, Block
from .protection import Protection
from .memory import ContextManager
from .ipc import IPC
from .scheduler import Scheduler, FCFS, compute_metrics

DEFAULT_SYSTEM_PROMPT = ("You are an agent running on Mini Agent OS. Use the tools to reach your goal, "
                         "then reply with a short final answer.")
MAX_MALFORMED_STREAK = 3


class Kernel:  # INTERFACE
    def __init__(self, llm, scheduler: Scheduler = None, sandbox_root=".", max_steps: int = 20,
                 context_tokens=None, context_policy: str = "fifo",
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT, quiet: bool = False):
        self.llm = llm
        self.scheduler = scheduler or FCFS()
        self.root = Path(sandbox_root)
        (self.root / "shared").mkdir(parents=True, exist_ok=True)
        (self.root / "home").mkdir(parents=True, exist_ok=True)
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.quiet = quiet

        self.clock = 0
        self.procs = {}           # pid -> PCB
        self.events = []          # the event log
        self.timeline = []        # (pid, start_ms, end_ms) running segments
        self.blocked_segments = []  # (pid, start_ms, end_ms)
        self._next_pid = 1
        self._warned = set()

        self.protection = Protection(self.root)
        self.fs = FileService(self.protection)
        self.memory = ContextManager(context_tokens, context_policy)
        self.ipc = IPC(self)
        self.syscalls = SyscallTable(self)

    # ------------------------------------------------------------ helpers

    def log(self, event, pcb=None, **data):
        entry = {"t": self.clock, "event": event}
        if pcb is not None:
            entry["pid"], entry["agent"] = pcb.pid, pcb.name
        entry.update(data)
        self.events.append(entry)

    def find(self, name):
        return next((p for p in self.procs.values() if p.name == name), None)

    def _optional(self, label, fn, *args, default=None):
        try:
            return fn(*args)
        except NotImplementedError:
            if label not in self._warned:
                self._warned.add(label)
                if not self.quiet:
                    print(f"[agentos] {label} is not implemented yet - skipped", file=sys.stderr)
            return default

    def _enforce(self, pcb):
        self._optional("memory.enforce (M3)", self.memory.enforce, pcb, self)

    # ------------------------------------------------------------ processes

    def spawn(self, name, goal, capabilities=(), priority=0, arrival_ms=0) -> int:
        if self.find(name) is not None:
            raise ValueError(f"agent name {name!r} is already used")
        pid = self._next_pid
        self._next_pid += 1
        pcb = PCB(pid=pid, name=name, goal=goal, capabilities=set(capabilities),
                  priority=priority, arrival_ms=arrival_ms)
        pcb.messages = [{"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": goal}]
        (self.root / "home" / name).mkdir(parents=True, exist_ok=True)
        self.procs[pid] = pcb
        self.log("SPAWN", pcb, arrival_ms=arrival_ms, priority=priority, capabilities=sorted(pcb.capabilities))
        return pid

    def wake(self, pcb, result):
        """Unblock a BLOCKED agent and deliver `result` as the answer to the
        call it was waiting in."""
        if pcb.state != State.BLOCKED:
            return
        pcb.blocked_ms += self.clock - pcb.blocked_since
        self.blocked_segments.append((pcb.pid, pcb.blocked_since, self.clock))
        pcb.blocked_on, pcb.blocked_since = None, None
        self._deliver(pcb, result)
        pcb.state = State.READY
        pcb.ready_since = self.clock
        self.log("WAKE", pcb)

    def terminate(self, pcb, reason, answer=None):
        if pcb.state == State.TERMINATED:
            return
        if pcb.state == State.BLOCKED and pcb.blocked_since is not None:
            pcb.blocked_ms += self.clock - pcb.blocked_since
            self.blocked_segments.append((pcb.pid, pcb.blocked_since, self.clock))
            pcb.blocked_since = None
        pcb.state = State.TERMINATED
        pcb.finish_ms = self.clock
        pcb.exit_reason = reason
        pcb.answer = answer
        self.log("EXIT", pcb, reason=reason)
        self._optional("ipc.release_all (M4)", self.ipc.release_all, pcb)

    def _deliver(self, pcb, result):
        if isinstance(result, Ok):
            payload = {"ok": True, "result": result.value}
        else:
            payload = {"ok": False, "error": result.error}
        pcb.messages.append({"role": "tool", "content": json.dumps(payload)})
        self._enforce(pcb)

    def _check_deadlock(self):
        cycle = self._optional("ipc.find_deadlock (M4)", self.ipc.find_deadlock)
        if not cycle:
            return False
        victim_pid = self._optional("ipc.choose_victim (M4)", self.ipc.choose_victim, cycle, default=max(cycle))
        victim = self.procs[victim_pid]
        self.log("DEADLOCK", victim, cycle=[self.procs[p].name for p in cycle], victim=victim.name)
        self.terminate(victim, "killed_deadlock")
        return True

    # ------------------------------------------------------------ one step

    def step(self, pcb):
        if pcb.steps >= self.max_steps:
            self.terminate(pcb, "step_limit")
            return
        self._enforce(pcb)
        meta = {"agent": pcb.name, "pid": pcb.pid, "step": pcb.steps}
        resp = self.llm.complete([dict(m) for m in pcb.messages], TOOL_SPECS, meta)
        self.clock += resp.latency_ms
        pcb.service_ms += resp.latency_ms
        pcb.steps += 1

        if resp.kind == "text":
            pcb.messages.append({"role": "assistant", "content": resp.text or ""})
            self.log("ANSWER", pcb, text=(resp.text or "")[:80])
            self.terminate(pcb, "done", answer=resp.text)
            return

        call = {"tool": resp.tool, "args": resp.args}
        pcb.messages.append({"role": "assistant", "content": json.dumps(call, default=str)})
        self.log("SYSCALL", pcb, tool=resp.tool, args=resp.args)
        result = self.syscalls.dispatch(pcb, resp.tool, resp.args)

        if isinstance(result, Block):
            pcb.state = State.BLOCKED
            pcb.blocked_on = result.on
            pcb.blocked_since = self.clock
            self.log("BLOCK", pcb, on=result.on)
            if result.on.startswith("lock:"):
                self._check_deadlock()
            return

        if isinstance(result, Err) and result.error.startswith("malformed"):
            pcb.malformed_streak += 1
            self.log("MALFORMED", pcb, error=result.error)
        else:
            pcb.malformed_streak = 0
        self._deliver(pcb, result)
        if pcb.malformed_streak >= MAX_MALFORMED_STREAK:
            self.terminate(pcb, "malformed")

    # ------------------------------------------------------------ main loop

    def run(self) -> dict:
        while True:
            alive = [p for p in self.procs.values() if p.state != State.TERMINATED]
            if not alive:
                break
            for p in alive:
                if p.state == State.NEW and p.arrival_ms <= self.clock:
                    p.state = State.READY
                    p.ready_since = p.arrival_ms
                    self.log("ARRIVE", p)
            ready = [p for p in alive if p.state == State.READY]
            if not ready:
                waiting = [p for p in alive if p.state == State.NEW]
                if waiting:
                    self.clock = max(self.clock, min(p.arrival_ms for p in waiting))
                    continue
                if self._check_deadlock():
                    continue
                for p in alive:
                    if p.state == State.BLOCKED:
                        self.terminate(p, "blocked_forever")
                continue

            pcb = self.scheduler.pick_next(ready, self.clock)
            q = self.scheduler.quantum(pcb)
            pcb.state = State.RUNNING
            if pcb.start_ms is None:
                pcb.start_ms = self.clock
            seg_start = self.clock
            self.log("DISPATCH", pcb, quantum=q)
            used = 0
            while pcb.state == State.RUNNING and (q is None or used < q):
                self.step(pcb)
                used += 1
            self.timeline.append((pcb.pid, seg_start, self.clock))
            if pcb.state == State.RUNNING:
                pcb.state = State.READY
                pcb.ready_since = self.clock
                self.log("PREEMPT", pcb)
        return self.report()

    def report(self) -> dict:
        pcbs = sorted(self.procs.values(), key=lambda p: p.pid)
        metrics = self._optional("scheduler.compute_metrics (M2)", compute_metrics, pcbs, self.clock)
        fields = ("pid", "name", "exit_reason", "answer", "priority", "arrival_ms", "start_ms", "finish_ms",
                  "service_ms", "blocked_ms", "steps", "denied", "evictions", "page_faults", "max_context_tokens")
        return {
            "end_ms": self.clock,
            "scheduler": self.scheduler.name,
            "agents": [{f: getattr(p, f) for f in fields} for p in pcbs],
            "metrics": metrics,
            "events": self.events,
            "timeline": self.timeline,
            "blocked_segments": self.blocked_segments,
        }
