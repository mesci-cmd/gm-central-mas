"""Small context accounting helpers used by the integration layer."""

from __future__ import annotations


def estimate_tokens(text: str) -> int:
    """Conservative model-independent approximation used only for audits."""

    return (len(text) + 3) // 4
