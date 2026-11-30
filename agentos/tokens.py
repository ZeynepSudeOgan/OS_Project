"""Token counting used everywhere in the kernel (GIVEN - do not change).

A "token" here is simply a whitespace-separated word. Real tokenizers are
more complex, but this keeps memory accounting easy to reason about.
"""


def count_tokens(text) -> int:
    return len(str(text).split())
