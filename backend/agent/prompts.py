"""The text sent to the model."""

ISSUE_BODY_LIMIT = 8_000  # characters, starting value


def issue_text(title: str, body: str) -> tuple[str, bool]:
    """The issue as every method sees it, and whether the body had to be cut."""
    truncated = len(body) > ISSUE_BODY_LIMIT
    if truncated:
        body = body[:ISSUE_BODY_LIMIT] + "\n[issue text cut here]"
    return f"{title}\n\n{body}", truncated
