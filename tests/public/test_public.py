"""Public tests: a small sample of what the hidden tests check.

Run from the project root:   python -m pytest tests/public
Passing these does NOT mean the hidden tests pass - write your own tests in
tests/team/ for the cases the requirements describe.
"""

import json

import pytest

from _helpers import make_kernel, rd, ls, wr, send, RECV, acq, rel, recall, txt, tool_results, events, dispatch_order


# ---------------------------------------------------------------- M1

def test_m1_validation():
    from agentos.kernel import validate_call
    assert validate_call("read_file", {"path": "shared/a.txt"}) is None
    assert validate_call("read_flie", {"path": "shared/a.txt"}).startswith("malformed")
    assert validate_call("read_file", {"path": 42}).startswith("malformed")
    assert validate_call("read_file", {}).startswith("malformed")


def test_m1_sandbox(tmp_path):
    k = make_kernel(tmp_path, {})
    k.spawn("alice", "g", ["fs.read"])
    k.spawn("bob", "g", ["fs.read"])
    p = k.find("alice")
    for bad in ["/etc/passwd", "../x", "home/bob/notes.txt", "home"]:
        with pytest.raises(PermissionError):
            k.protection.resolve(p, bad)
    k.protection.resolve(p, "shared/a.txt")
    k.protection.resolve(p, "home/alice/a.txt")


def test_m1_denied_and_malformed_end_to_end(tmp_path):
    bad = {"tool": "nope", "args": {}}
    k = make_kernel(tmp_path, {"snoop": [rd("/etc/passwd"), wr("shared/x", "x"), txt()],
                               "sloppy": [bad, bad, bad, txt("never")]})
    k.spawn("snoop", "g", ["fs.read"])
    k.spawn("sloppy", "g", ["fs.read"])
    k.run()
    assert k.find("snoop").denied == 2 and k.find("snoop").exit_reason == "done"
    assert k.find("sloppy").exit_reason == "malformed"


# ---------------------------------------------------------------- M2

def test_m2_round_robin_order(tmp_path):
    k = make_kernel(tmp_path, {"a": [ls("shared")] * 2 + [txt()], "b": [ls("shared")] * 2 + [txt()]},
                    scheduler="rr", quantum=1)
    k.spawn("a", "g", ["fs.read"])
    k.spawn("b", "g", ["fs.read"])
    k.run()
    assert dispatch_order(k) == ["a", "b", "a", "b", "a", "b"]


def test_m2_fcfs_metrics(tmp_path):
    k = make_kernel(tmp_path, {"a": [ls("shared")] * 2 + [txt()], "b": [ls("shared"), txt()]})
    k.spawn("a", "g", ["fs.read"])
    k.spawn("b", "g", ["fs.read"])
    m = k.run()["metrics"]
    assert m["per_agent"]["b"] == {"turnaround_ms": 500, "waiting_ms": 300, "response_ms": 300}
    assert m["throughput_per_s"] == pytest.approx(4.0)


# ---------------------------------------------------------------- M3

def test_m3_fifo_eviction(tmp_path):
    k = make_kernel(tmp_path, {}, context_tokens=12, system_prompt="sys")
    k.spawn("a", "goal", [])
    p = k.find("a")
    p.messages += [{"role": "tool", "content": c} for c in ("a a a a a", "b b b b b", "c c c c c")]
    k.memory.enforce(p, k)
    assert [m["content"] for m in p.messages] == ["sys", "goal", "b b b b b", "c c c c c"]
    assert [m["content"] for m in p.swap] == ["a a a a a"]


def test_m3_recall(tmp_path):
    k = make_kernel(tmp_path, {})
    k.spawn("a", "goal", [])
    p = k.find("a")
    p.swap = [{"role": "tool", "content": c} for c in ("one", "two", "three")]
    assert k.memory.recall(p, 2, k).value == {"recalled": ["two", "three"]}
    assert p.page_faults == 1


# ---------------------------------------------------------------- M4

def test_m4_producer_consumer(tmp_path):
    k = make_kernel(tmp_path, {"p": [send("c", "1"), send("c", "2"), txt()], "c": [RECV, RECV, txt()]},
                    scheduler="rr", quantum=1)
    k.spawn("c", "g", ["ipc"])
    k.spawn("p", "g", ["ipc"])
    k.run()
    assert [r["result"]["text"] for r in tool_results(k.find("c"))] == ["1", "2"]


def test_m4_deadlock(tmp_path):
    k = make_kernel(tmp_path, {"alpha": [acq("A"), acq("B"), rel("B"), rel("A"), txt()],
                               "beta": [acq("B"), acq("A"), rel("A"), rel("B"), txt()]},
                    scheduler="rr", quantum=1)
    k.spawn("alpha", "g", ["lock"])
    k.spawn("beta", "g", ["lock"])
    k.run()
    assert k.find("beta").exit_reason == "killed_deadlock"
    assert k.find("alpha").exit_reason == "done"
    assert len(events(k, "DEADLOCK")) == 1
