"""Load a workload JSON file and build a ready-to-run kernel (GIVEN).

Workload format:
{
  "name": "hello",
  "llm":    {"type": "scripted", "seed": 7, "latency_ms": [200, 800]},
  "kernel": {"scheduler": "rr", "quantum": 2, "max_steps": 20,
             "context_tokens": null, "context_policy": "fifo"},
  "files":  {"shared/hello.txt": "hello world"},
  "agents": [
    {"name": "reader", "goal": "read the greeting", "capabilities": ["fs.read"],
     "priority": 0, "arrival_ms": 0,
     "script": [{"tool": "read_file", "args": {"path": "shared/hello.txt"}},
                {"text": "the file says hello"}]}
  ]
}
llm.type: "scripted" (uses each agent's "script"), "rule" (uses each agent's
"goal"), "faulty" (adds "base": "scripted" | "rule", "rate", "kinds"),
"ollama" (optional, adds "model").
"""

import json
import tempfile
from pathlib import Path

from .kernel import Kernel, make_scheduler
from .llm import ScriptedLLM, RuleLLM, FaultyLLM


def load_workload(path) -> dict:
    with open(path) as f:
        return json.load(f)


def build_llm(wl: dict, overrides: dict = None):
    cfg = dict(wl.get("llm", {}))
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    kind = cfg.get("type", "scripted")
    seed = cfg.get("seed", 0)
    lat = tuple(cfg.get("latency_ms", (200, 800)))

    def base(name):
        if name == "scripted":
            return ScriptedLLM({a["name"]: a.get("script", []) for a in wl["agents"]}, seed=seed, latency_ms=lat)
        if name == "rule":
            return RuleLLM(seed=seed, latency_ms=lat)
        if name == "ollama":
            from .llm.ollama_adapter import OllamaLLM
            return OllamaLLM(model=cfg.get("model", "llama3.2:3b"))
        raise ValueError(f"unknown llm type {name!r}")

    if kind == "faulty":
        return FaultyLLM(base(cfg.get("base", "scripted")), rate=cfg.get("rate", 0.2), seed=seed,
                         kinds=cfg.get("kinds", ("malformed", "bad_args", "forbidden")))
    return base(kind)


def build_kernel(wl: dict, sandbox_root=None, kernel_overrides: dict = None, llm_overrides: dict = None,
                 quiet: bool = False) -> Kernel:
    kcfg = dict(wl.get("kernel", {}))
    kcfg.update({k: v for k, v in (kernel_overrides or {}).items() if v is not None})
    root = Path(sandbox_root) if sandbox_root else Path(tempfile.mkdtemp(prefix="agentos-"))
    for rel, content in wl.get("files", {}).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    kernel = Kernel(
        llm=build_llm(wl, llm_overrides),
        scheduler=make_scheduler(kcfg.get("scheduler", "fcfs"), kcfg.get("quantum", 2)),
        sandbox_root=root,
        max_steps=kcfg.get("max_steps", 20),
        context_tokens=kcfg.get("context_tokens"),
        context_policy=kcfg.get("context_policy", "fifo"),
        quiet=quiet,
    )
    for a in wl["agents"]:
        kernel.spawn(a["name"], a.get("goal", ""), a.get("capabilities", []),
                     priority=a.get("priority", 0), arrival_ms=a.get("arrival_ms", 0))
    return kernel
