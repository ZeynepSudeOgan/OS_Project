"""CPU scheduling (M2): who gets the LLM next, and for how many steps.

One "step" = one LLM call plus the system call it asks for. The kernel
calls pick_next(ready, now_ms) whenever the LLM is free, then lets the chosen
agent run quantum(pcb) steps (None = until it finishes or blocks).

pcb.ready_since is when the agent last entered the ready queue, so sorting
by (ready_since, pid) gives the queue order.
"""


class Scheduler:  # INTERFACE
    name = "base"

    def pick_next(self, ready: list, now_ms: int):
        raise NotImplementedError

    def quantum(self, pcb):
        return None


class FCFS(Scheduler):
    """First come, first served, non-preemptive (GIVEN - a worked example)."""
    name = "fcfs"

    def pick_next(self, ready, now_ms):
        return min(ready, key=lambda p: (p.ready_since, p.pid))

    def quantum(self, pcb):
        return None


class RoundRobin(Scheduler):  # INTERFACE
    """Round-robin: queue order, at most `quantum` steps per dispatch.
    A preempted agent goes to the back of the queue (the kernel sets its
    ready_since to the current time)."""
    name = "rr"

    def __init__(self, quantum: int = 2):
        if quantum < 1:
            raise ValueError("quantum must be >= 1")
        self.q = quantum

    def pick_next(self, ready, now_ms):
        # Front of the queue: earliest ready_since, ties broken by pid.
        return min(ready, key=lambda p: (p.ready_since, p.pid))

    def quantum(self, pcb):
        return self.q


class PriorityScheduler(Scheduler):  # INTERFACE
    """Non-preemptive priority: highest pcb.priority first; ties by
    ready_since, then by pid."""
    name = "priority"

    def pick_next(self, ready, now_ms):
        # Higher priority number wins; then earlier ready_since; then lower pid.
        return min(ready, key=lambda p: (-p.priority, p.ready_since, p.pid))

    def quantum(self, pcb):
        return None  # non-preemptive: runs until it finishes or blocks


def make_scheduler(name: str, quantum: int = 2) -> Scheduler:  # GIVEN
    name = name.lower()
    if name == "fcfs":
        return FCFS()
    if name == "rr":
        return RoundRobin(quantum)
    if name == "priority":
        return PriorityScheduler()
    raise ValueError(f"unknown scheduler {name!r} (fcfs, rr, priority)")


def compute_metrics(pcbs: list, end_ms: int) -> dict:  # INTERFACE
    """Scheduling metrics for a finished run, all times in virtual ms.

    Per agent (key = agent name):
        turnaround_ms = finish_ms - arrival_ms
        waiting_ms    = turnaround_ms - service_ms - blocked_ms   (time spent READY)
        response_ms   = start_ms - arrival_ms                     (until first dispatch)
    Whole run:
        avg_turnaround_ms, avg_waiting_ms, avg_response_ms  (means over agents)
        makespan_ms        = end_ms - earliest arrival
        throughput_per_s   = number of agents / (makespan_ms / 1000), 0 if makespan is 0

    Return:
        {"per_agent": {name: {"turnaround_ms", "waiting_ms", "response_ms"}},
         "avg_turnaround_ms", "avg_waiting_ms", "avg_response_ms",
         "makespan_ms", "throughput_per_s"}
    """
    per_agent = {}
    for p in pcbs:
        # An agent that never finished/started is measured up to end_ms.
        finish = p.finish_ms if p.finish_ms is not None else end_ms
        start = p.start_ms if p.start_ms is not None else end_ms
        turnaround = finish - p.arrival_ms
        per_agent[p.name] = {
            "turnaround_ms": turnaround,
            "waiting_ms": turnaround - p.service_ms - p.blocked_ms,
            "response_ms": start - p.arrival_ms,
        }

    n = len(per_agent)
    if n == 0:
        return {"per_agent": {}, "avg_turnaround_ms": 0, "avg_waiting_ms": 0,
                "avg_response_ms": 0, "makespan_ms": 0, "throughput_per_s": 0}

    def mean(key):
        return sum(a[key] for a in per_agent.values()) / n

    makespan = end_ms - min(p.arrival_ms for p in pcbs)
    return {
        "per_agent": per_agent,
        "avg_turnaround_ms": mean("turnaround_ms"),
        "avg_waiting_ms": mean("waiting_ms"),
        "avg_response_ms": mean("response_ms"),
        "makespan_ms": makespan,
        "throughput_per_s": n / (makespan / 1000) if makespan > 0 else 0,
    }
