
"""Custom tests for M3: Memory Management."""

from types import SimpleNamespace

from agentos.kernel.memory import ContextManager
from agentos.kernel.syscalls import Ok, Err


class MockKernel:
    def __init__(self):
        self.events = []

    def log(self, event, pcb, **kwargs):
        self.events.append((event, kwargs))


def make_pcb(contents=()):
    return SimpleNamespace(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "goal"},
        ] + [
            {"role": "tool", "content": c}
            for c in contents
        ],
        swap=[],
        evictions=0,
        page_faults=0,
        max_context_tokens=0,
    )


# Test 1: FIFO eviction
def test_fifo_eviction():
    memory = ContextManager(12, "fifo")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 5, "b " * 5, "c " * 5])

    memory.enforce(pcb, kernel)

    assert memory.tokens(pcb) == 12
    assert pcb.evictions == 1
    assert pcb.swap[0]["content"] == "a " * 5


# Test 2: Pinned messages must remain
def test_pinned_messages():
    memory = ContextManager(2, "fifo")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 10, "b " * 10])

    memory.enforce(pcb, kernel)

    assert len(pcb.messages) == 2
    assert pcb.messages[0]["content"] == "sys"
    assert pcb.messages[1]["content"] == "goal"


# Test 3: Summarize eviction
def test_summarize_eviction():
    memory = ContextManager(20, "summarize")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 15, "b " * 15])

    memory.enforce(pcb, kernel)

    assert len(pcb.messages) == 3
    assert pcb.messages[2]["summary"] is True
    assert len(pcb.swap) == 2
    assert pcb.evictions == 1
    assert memory.tokens(pcb) <= 20


# Test 4: Summarize fallback to FIFO
def test_summarize_fallback():
    memory = ContextManager(5, "summarize")
    kernel = MockKernel()
    pcb = make_pcb(["a a", "b b"])

    memory.enforce(pcb, kernel)

    assert pcb.evictions == 1
    assert pcb.swap[0]["content"] == "a a"
    assert memory.tokens(pcb) <= 5


# Test 5: Single unpinned message
def test_single_message():
    memory = ContextManager(5, "summarize")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 10])

    memory.enforce(pcb, kernel)

    assert len(pcb.messages) == 2
    assert len(pcb.swap) == 1
    assert pcb.evictions == 1


# Test 6: Multiple evictions
def test_multiple_evictions():
    memory = ContextManager(7, "fifo")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 5, "b " * 5, "c " * 5])

    memory.enforce(pcb, kernel)

    assert pcb.evictions == 2
    assert len(pcb.swap) == 2
    assert memory.tokens(pcb) == 7


# Test 7: Unlimited capacity
def test_unlimited_capacity():
    memory = ContextManager(None, "fifo")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 100])

    memory.enforce(pcb, kernel)

    assert pcb.evictions == 0
    assert len(pcb.swap) == 0
    assert len(pcb.messages) == 3


# Test 8: Recall order
def test_recall_order():
    memory = ContextManager()
    kernel = MockKernel()
    pcb = make_pcb()

    pcb.swap = [
        {"role": "tool", "content": "one"},
        {"role": "tool", "content": "two"},
        {"role": "tool", "content": "three"},
    ]

    result = memory.recall(pcb, 2, kernel)

    assert isinstance(result, Ok)
    assert result.value == {"recalled": ["two", "three"]}
    assert len(pcb.swap) == 1
    assert pcb.page_faults == 1


# Test 9: Invalid recall arguments
def test_invalid_recall():
    memory = ContextManager()
    kernel = MockKernel()
    pcb = make_pcb()

    assert isinstance(memory.recall(pcb, 0, kernel), Err)
    assert isinstance(memory.recall(pcb, -1, kernel), Err)
    assert pcb.page_faults == 0
    assert len(kernel.events) == 0


# Test 10: Recall with empty swap
def test_empty_swap():
    memory = ContextManager()
    kernel = MockKernel()
    pcb = make_pcb()

    result = memory.recall(pcb, 2, kernel)

    assert isinstance(result, Ok)
    assert result.value == {"recalled": []}
    assert pcb.page_faults == 1


# Test 11: Recall more messages than available
def test_large_recall():
    memory = ContextManager()
    kernel = MockKernel()
    pcb = make_pcb()

    pcb.swap = [
        {"role": "tool", "content": "one"},
        {"role": "tool", "content": "two"},
    ]

    result = memory.recall(pcb, 10, kernel)

    assert result.value == {"recalled": ["one", "two"]}
    assert len(pcb.swap) == 0
    assert pcb.page_faults == 1


# Test 12: Counters and event logging
def test_counters_and_logs():
    memory = ContextManager(7, "fifo")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 5, "b " * 5])

    memory.enforce(pcb, kernel)

    assert pcb.evictions == 1
    assert pcb.max_context_tokens == 7
    assert kernel.events[0][0] == "EVICT"
    assert kernel.events[0][1]["policy"] == "fifo"
    assert kernel.events[0][1]["tokens"] == 7

    memory.recall(pcb, 1, kernel)

    assert pcb.page_faults == 1
    assert kernel.events[1][0] == "PAGE_FAULT"
    assert kernel.events[1][1]["k"] == 1
    assert kernel.events[1][1]["returned"] == 1


# Test 13: Pinned messages exceed capacity
def test_pinned_overflow():
    memory = ContextManager(1, "fifo")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 5])

    memory.enforce(pcb, kernel)

    assert len(pcb.messages) == 2
    assert pcb.evictions == 1
    assert memory.tokens(pcb) == 2
    assert pcb.max_context_tokens == 2


# ---------------------------------------------------------------- regression tests


# Test 14: Context exactly at capacity must not be evicted
def test_exact_capacity_no_eviction():
    memory = ContextManager(12, "fifo")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 5, "b " * 5])  # 1 + 1 + 5 + 5 = 12 tokens

    memory.enforce(pcb, kernel)

    assert memory.tokens(pcb) == 12
    assert len(pcb.messages) == 4
    assert pcb.swap == []
    assert pcb.evictions == 0
    assert kernel.events == []
    assert pcb.max_context_tokens == 12


# Test 15: Repeated enforce calls must not evict again once the context fits
def test_repeated_enforce_no_duplicate_evictions():
    memory = ContextManager(7, "fifo")
    kernel = MockKernel()
    pcb = make_pcb(["a " * 5, "b " * 5])

    for _ in range(4):
        memory.enforce(pcb, kernel)

    assert pcb.evictions == 1
    assert [m["content"] for m in pcb.swap] == ["a " * 5]
    assert [m["content"] for m in pcb.messages] == ["sys", "goal", "b " * 5]
    assert [e[0] for e in kernel.events] == ["EVICT"]


# Test 16: Sequential recalls drain swap newest-first, each in chronological order
def test_sequential_recalls():
    memory = ContextManager()
    kernel = MockKernel()
    pcb = make_pcb()
    pcb.swap = [
        {"role": "tool", "content": c}
        for c in ("one", "two", "three", "four")
    ]

    assert memory.recall(pcb, 1, kernel).value == {"recalled": ["four"]}
    assert memory.recall(pcb, 2, kernel).value == {"recalled": ["two", "three"]}
    assert memory.recall(pcb, 5, kernel).value == {"recalled": ["one"]}
    assert memory.recall(pcb, 1, kernel).value == {"recalled": []}

    assert pcb.swap == []
    assert pcb.page_faults == 4
    assert [e[1]["returned"] for e in kernel.events] == [1, 2, 1, 0]


# Test 17: Agents sharing one kernel keep separate contexts, swap and counters
def test_memory_isolation_between_agents(tmp_path):
    from _helpers import make_kernel

    k = make_kernel(tmp_path, {}, context_tokens=7, system_prompt="sys")
    k.spawn("a", "goal", [])
    k.spawn("b", "goal", [])
    a, b = k.find("a"), k.find("b")
    a.messages += [{"role": "tool", "content": c} for c in ("a " * 5, "b " * 5)]
    b.messages += [{"role": "tool", "content": "x y z"}]
    b.swap = [{"role": "tool", "content": "old-b"}]

    k.memory.enforce(a, k)
    k.memory.enforce(b, k)

    assert [m["content"] for m in a.swap] == ["a " * 5]
    assert a.evictions == 1
    assert [m["content"] for m in b.messages] == ["sys", "goal", "x y z"]
    assert [m["content"] for m in b.swap] == ["old-b"]
    assert b.evictions == 0

    assert k.memory.recall(b, 5, k).value == {"recalled": ["old-b"]}
    assert b.page_faults == 1
    assert a.page_faults == 0
    assert [m["content"] for m in a.swap] == ["a " * 5]


# Test 18: Zero capacity evicts every unpinned message but keeps the pinned ones
def test_zero_capacity_keeps_pinned():
    for policy in ("fifo", "summarize"):
        memory = ContextManager(0, policy)
        kernel = MockKernel()
        pcb = make_pcb(["a a", "b b", "c c"])

        memory.enforce(pcb, kernel)

        assert [m["content"] for m in pcb.messages] == ["sys", "goal"], policy
        assert memory.tokens(pcb) == 2, policy
        assert [m["content"] for m in pcb.swap] == ["a a", "b b", "c c"], policy
        assert pcb.evictions == 3, policy
        assert pcb.max_context_tokens == 2, policy
