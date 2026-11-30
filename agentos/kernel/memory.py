
"""Context memory (M3): the context window is the agent's RAM.

pcb.messages is the context. The first PINNED messages (system prompt and
goal) are never evicted. pcb.swap holds evicted messages, oldest first.
"""

from .syscalls import Ok, Err
from ..tokens import count_tokens

PINNED = 2
POLICIES = ("fifo", "summarize")


class ContextManager:  # INTERFACE
    def __init__(self, capacity_tokens=None, policy="fifo"):
        if policy not in POLICIES:
            raise ValueError(
                f"unknown policy {policy!r}, use one of {POLICIES}"
            )

        self.capacity = capacity_tokens
        self.policy = policy

    # ------------------------------------------------------------ GIVEN

    @staticmethod
    def tokens(pcb) -> int:
        return sum(count_tokens(m["content"]) for m in pcb.messages)

    @staticmethod
    def summarize(a: dict, b: dict) -> dict:
        """Merge two messages into one shorter message (GIVEN)."""
        head = lambda m: " ".join(str(m["content"]).split()[:6])

        return {
            "role": "system",
            "content": f"[summary] {head(a)} | {head(b)}",
            "summary": True
        }

    # ------------------------------------------------------------ M3: YOUR CODE

    def enforce(self, pcb, kernel) -> None:  # INTERFACE
        """Make the context fit within the configured token capacity."""

        while (
            self.capacity is not None
            and self.tokens(pcb) > self.capacity
            and len(pcb.messages) > PINNED
        ):
            summarized = False

            # Summarize policy
            if (
                self.policy == "summarize"
                and len(pcb.messages) >= PINNED + 2
            ):
                a = pcb.messages[PINNED]
                b = pcb.messages[PINNED + 1]

                summary = self.summarize(a, b)

                original_tokens = (
                    count_tokens(a["content"])
                    + count_tokens(b["content"])
                )

                summary_tokens = count_tokens(summary["content"])

                # Use the summary only if it reduces token usage
                if summary_tokens < original_tokens:
                    pcb.swap.extend([a, b])

                    pcb.messages[PINNED:PINNED + 2] = [summary]

                    summarized = True

            # FIFO policy or summarize fallback
            if not summarized:
                oldest = pcb.messages.pop(PINNED)
                pcb.swap.append(oldest)

            # Record the eviction
            pcb.evictions += 1

            kernel.log(
                "EVICT",
                pcb,
                policy=self.policy,
                tokens=self.tokens(pcb)
            )

        # Update the maximum context size
        pcb.max_context_tokens = max(
            pcb.max_context_tokens,
            self.tokens(pcb)
        )

    def recall(self, pcb, k, kernel):  # INTERFACE
        """Recall the most recently swapped messages."""

        # Validate the argument
        if k < 1:
            return Err("bad_argument")

        # Retrieve the most recent k messages
        recalled = pcb.swap[-k:]

        # Remove recalled messages from swap
        del pcb.swap[-k:]

        # Record the page fault
        pcb.page_faults += 1

        kernel.log(
            "PAGE_FAULT",
            pcb,
            k=k,
            returned=len(recalled)
        )

        # Return message contents in chronological order
        return Ok({
            "recalled": [m["content"] for m in recalled]
        })
