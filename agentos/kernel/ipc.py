"""IPC, locks and deadlock handling (M4).

Kernel helpers you will need:
  kernel.find(name)        -> PCB or None (agents by name)
  kernel.procs             -> {pid: PCB}
  kernel.wake(pcb, result) -> unblock a BLOCKED agent; `result` (Ok/Err) is
                              delivered to it as the answer to its waiting call
  kernel.log(event, pcb, **data)
"""

from collections import defaultdict, deque

from .process import State
from .syscalls import Ok, Err, Block

MAILBOX_CAPACITY = 8


class IPC:  # INTERFACE
    def __init__(self, kernel):
        self.kernel = kernel
        self.mailboxes = defaultdict(deque)     # agent name -> deque of {"from", "text"}
        self.lock_owner = {}                    # lock name -> owner pid
        self.lock_waiters = defaultdict(deque)  # lock name -> deque of waiting pids (FIFO)

    # ------------------------------------------------------------ mailboxes

    def send(self, pcb, to, text):  # INTERFACE
        """Unknown agent -> Err("no_such_agent"); terminated -> Err("receiver_exited").
        If the receiver is BLOCKED on "recv", wake it with
        Ok({"from": pcb.name, "text": text}) instead of queueing.
        Otherwise a full mailbox (MAILBOX_CAPACITY) -> Err("mailbox_full"),
        else append. Success -> Ok({"sent": True})."""
        # TODO M4: deliver or queue a message
        raise NotImplementedError("M4: deliver or queue a message")

    def recv(self, pcb):  # INTERFACE
        """Oldest message -> Ok({"from": ..., "text": ...}); empty -> Block("recv")."""
        # TODO M4: take a message or block
        raise NotImplementedError("M4: take a message or block")

    # ------------------------------------------------------------ locks

    def acquire(self, pcb, name):  # INTERFACE
        """Free -> take it (owner = pcb.pid, add to pcb.locks_held), Ok({"acquired": name}).
        Already held by this agent -> Ok({"acquired": name}).
        Held by another -> add pcb.pid to the FIFO waiters and return Block("lock:" + name)."""
        # TODO M4: take the lock or wait for it
        raise NotImplementedError("M4: take the lock or wait for it")

    def release(self, pcb, name):  # INTERFACE
        """Not the owner -> Err("not_owner"). Otherwise remove it from
        pcb.locks_held and hand it to the longest waiter, if any (make it the
        owner, add to its locks_held, wake it with Ok({"acquired": name})).
        Success -> Ok({"released": name})."""
        # TODO M4: release and hand over to the next waiter
        raise NotImplementedError("M4: release and hand over to the next waiter")

    def release_all(self, pcb):  # INTERFACE
        """Called by the kernel when an agent terminates: release every lock it
        holds (waking waiters) and remove it from every waiter queue."""
        # TODO M4: clean up after an exiting agent
        raise NotImplementedError("M4: clean up after an exiting agent")

    # ------------------------------------------------------------ deadlock

    def wait_for_graph(self) -> dict:  # INTERFACE
        """{waiting pid: pid of the owner of the lock it waits for}, for every
        BLOCKED agent whose blocked_on starts with "lock:"."""
        # TODO M4: build the wait-for graph
        raise NotImplementedError("M4: build the wait-for graph")

    def find_deadlock(self):  # INTERFACE
        """Return the list of pids in a cycle of the wait-for graph, or None.
        Each pid waits for at most one other, so following the edges from any
        start either ends or loops."""
        # TODO M4: detect a cycle
        raise NotImplementedError("M4: detect a cycle")

    def choose_victim(self, cycle) -> int:  # INTERFACE
        """The pid to kill: lowest priority first, then the highest pid (the youngest)."""
        # TODO M4: pick the victim
        raise NotImplementedError("M4: pick the victim")
