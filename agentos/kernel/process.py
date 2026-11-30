"""Process control block (GIVEN - INTERFACE).

You may add fields, but do not rename or remove any.
All times are in virtual milliseconds (the kernel's clock).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class State(str, Enum):  # INTERFACE
    NEW = "NEW"                # spawned, arrival time not reached yet
    READY = "READY"            # waiting for the LLM (the CPU)
    RUNNING = "RUNNING"        # currently dispatched
    BLOCKED = "BLOCKED"        # waiting on recv or a lock
    TERMINATED = "TERMINATED"


@dataclass
class PCB:  # INTERFACE
    pid: int
    name: str
    goal: str
    capabilities: set
    priority: int = 0          # higher number = more important
    arrival_ms: int = 0

    state: State = State.NEW
    messages: list = field(default_factory=list)   # the context window ("RAM")
    swap: list = field(default_factory=list)       # evicted messages, oldest first

    steps: int = 0             # LLM calls made so far
    malformed_streak: int = 0  # malformed calls in a row

    ready_since: int = 0       # when it last entered READY (queue order)
    start_ms: Optional[int] = None    # first dispatch
    finish_ms: Optional[int] = None
    service_ms: int = 0        # total LLM time used (CPU time)
    blocked_ms: int = 0        # total time spent BLOCKED
    blocked_since: Optional[int] = None
    blocked_on: Optional[str] = None  # "recv" or "lock:<name>"

    exit_reason: Optional[str] = None  # done | step_limit | malformed | killed_deadlock | blocked_forever
    answer: Optional[str] = None

    denied: int = 0
    evictions: int = 0
    page_faults: int = 0
    max_context_tokens: int = 0
    locks_held: list = field(default_factory=list)
