"""The one interface every LLM backend implements (GIVEN - INTERFACE).

The kernel only ever calls `complete`. It never knows whether it is talking
to a mock or to a real model.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMResponse:  # INTERFACE
    kind: str                      # "tool_call" or "text" (text = final answer)
    tool: Optional[str] = None     # e.g. "read_file"
    args: Optional[dict] = None    # e.g. {"path": "shared/notes.txt"}
    text: Optional[str] = None     # final answer when kind == "text"
    latency_ms: int = 0            # simulated duration of this call (the CPU burst)
    tokens_in: int = 0
    tokens_out: int = 0


class LLMBackend:  # INTERFACE
    def complete(self, messages: list, tools: dict, meta: dict) -> LLMResponse:
        """Return the next action for an agent.

        messages: the agent's current context, a list of
                  {"role": "system" | "user" | "assistant" | "tool", "content": str}
        tools:    the tool specs (see agentos.kernel.syscalls.TOOL_SPECS)
        meta:     {"agent": name, "pid": int, "step": int}  (step = calls made so far)
        """
        raise NotImplementedError
