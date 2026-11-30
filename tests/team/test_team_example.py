"""Your own tests go in this folder (3 of the code-quality points).

Copy this pattern: build a kernel with scripted agents, run it, check what
happened. With latency=(100, 100) every call takes exactly 100 ms, so you can
work out the expected times by hand.
"""

from _helpers import make_kernel, ls, txt


def test_example_single_agent_finishes(tmp_path):
    k = make_kernel(tmp_path, {"a": [ls("shared"), txt("bye")]})
    k.spawn("a", "List the shared folder.", ["fs.read"])
    k.run()
    a = k.find("a")
    assert a.exit_reason == "done"
    assert a.answer == "bye"
    assert a.finish_ms == 200
