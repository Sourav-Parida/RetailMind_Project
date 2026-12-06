"""Shared Day 19 helper: format passages."""

def format_passages(passages, separator="\n\n"):
    """Number passages consistently for prompts and citations."""
    return separator.join(
        f"[{number}] {p['source']} (chunk {p['chunk']}): {p['text']}"
        for number, p in enumerate(passages, 1)
    )
