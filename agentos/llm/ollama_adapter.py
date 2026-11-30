"""OPTIONAL example: a real local model through Ollama (https://ollama.com).

Not used by any test and earns no extra points. It shows how a real model
fits behind the same LLMBackend interface. To try it:

    ollama pull llama3.2:3b
    python run.py workloads/01_hello.json --llm ollama --model llama3.2:3b

Small models often produce bad tool calls - which is a good test of your
kernel's validation and protection code.
"""

import json
import time
import urllib.request

from .base import LLMBackend, LLMResponse

_TYPES = {str: "string", int: "integer"}


def _tool_schema(tools):
    out = []
    for name, spec in tools.items():
        props = {p: {"type": _TYPES[t]} for p, t in spec["params"].items()}
        out.append({"type": "function", "function": {
            "name": name, "description": spec["description"],
            "parameters": {"type": "object", "properties": props, "required": list(props)}}})
    return out


class OllamaLLM(LLMBackend):
    def __init__(self, model="llama3.2:3b", host="http://localhost:11434", timeout=120):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout

    def complete(self, messages, tools, meta):
        body = {"model": self.model, "stream": False, "tools": _tool_schema(tools),
                "messages": [{"role": m["role"], "content": m["content"]} for m in messages]}
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        latency = int((time.time() - t0) * 1000)
        msg = data.get("message", {})
        tin, tout = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
        calls = msg.get("tool_calls") or []
        if calls:
            fn = calls[0].get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            return LLMResponse(kind="tool_call", tool=fn.get("name"), args=args,
                               latency_ms=latency, tokens_in=tin, tokens_out=tout)
        return LLMResponse(kind="text", text=msg.get("content", ""), latency_ms=latency,
                           tokens_in=tin, tokens_out=tout)
