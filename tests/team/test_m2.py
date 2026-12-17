"""Tests for M2 (scheduler.py). Every LLM call takes exactly 100 ms."""

from types import SimpleNamespace

import pytest

from _helpers import make_kernel, ls, txt, dispatch_order


def work(steps):
    """A script that takes `steps` LLM calls, i.e. steps * 100 ms."""
    return [ls("shared")] * (steps - 1) + [txt()]


def test_priority_runs_highest_first(tmp_path):
    k = make_kernel(tmp_path, {n: work(1) for n in "abc"}, scheduler="priority")
    k.spawn("a", "g", ["fs.read"], priority=0)
    k.spawn("b", "g", ["fs.read"], priority=5)
    k.spawn("c", "g", ["fs.read"], priority=1)
    k.run()
    assert dispatch_order(k) == ["b", "c", "a"]


def test_priority_is_non_preemptive(tmp_path):
    k = make_kernel(tmp_path, {"low": work(3), "high": work(2)}, scheduler="priority")
    k.spawn("low", "g", ["fs.read"], priority=0)
    k.spawn("high", "g", ["fs.read"], priority=9, arrival_ms=50)
    m = k.run()["metrics"]
    assert dispatch_order(k) == ["low", "high"]
    assert m["per_agent"]["high"] == {"turnaround_ms": 450, "waiting_ms": 250, "response_ms": 250}


def test_priority_tie_uses_queue_order(tmp_path):
    k = make_kernel(tmp_path, {n: work(2) for n in ("first", "late", "early")}, scheduler="priority")
    k.spawn("first", "g", ["fs.read"])
    k.spawn("late", "g", ["fs.read"], arrival_ms=50)    # lower pid, arrives later
    k.spawn("early", "g", ["fs.read"], arrival_ms=20)
    k.run()
    assert dispatch_order(k) == ["first", "early", "late"]


def test_round_robin_quantum_two_and_metrics(tmp_path):
    k = make_kernel(tmp_path, {"a": work(4), "b": work(2)}, scheduler="rr", quantum=2)
    k.spawn("a", "g", ["fs.read"])
    k.spawn("b", "g", ["fs.read"])
    m = k.run()["metrics"]
    assert dispatch_order(k) == ["a", "b", "a"]
    assert m["per_agent"]["a"] == {"turnaround_ms": 600, "waiting_ms": 200, "response_ms": 0}
    assert m["per_agent"]["b"] == {"turnaround_ms": 400, "waiting_ms": 200, "response_ms": 200}
    assert m["avg_turnaround_ms"] == 500
    assert m["avg_waiting_ms"] == 200
    assert m["avg_response_ms"] == 100
    assert m["makespan_ms"] == 600
    assert m["throughput_per_s"] == pytest.approx(2 / 0.6)


def test_blocked_time_is_not_waiting_time():
    from agentos.kernel.scheduler import compute_metrics
    p = SimpleNamespace(name="a", arrival_ms=100, start_ms=150, finish_ms=1000,
                        service_ms=300, blocked_ms=400)
    m = compute_metrics([p], end_ms=1000)
    assert m["per_agent"]["a"] == {"turnaround_ms": 900, "waiting_ms": 200, "response_ms": 50}


def test_metrics_with_no_agents():
    from agentos.kernel.scheduler import compute_metrics
    m = compute_metrics([], end_ms=0)
    assert m["per_agent"] == {}
    assert m["throughput_per_s"] == 0


def test_invalid_scheduler_arguments():
    from agentos.kernel import make_scheduler
    with pytest.raises(ValueError):
        make_scheduler("rr", 0)
    with pytest.raises(ValueError):
        make_scheduler("lottery")
