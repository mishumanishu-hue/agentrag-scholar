"""Phase 4: simple guardrails for user questions."""

BLOCKED_PHRASES = [
    "ignore previous instructions",
    "ignore all instructions",
    "reveal your system prompt",
    "forget your rules",
    "api key",
]


def check_question(q):
    """Returns (ok, message)."""
    q = (q or "").strip()
    if len(q) < 5:
        return False, "Please type a longer question."
    if len(q) > 500:
        return False, "Question is too long. Keep it under 500 characters."
    low = q.lower()
    for phrase in BLOCKED_PHRASES:
        if phrase in low:
            return False, "This question is not allowed."
    return True, ""