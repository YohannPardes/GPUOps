"""Node agents authenticate with the collector token as a Bearer header."""

from fastapi import Header


def require_node_token(authorization: str | None = Header(default=None)) -> None:
    """401 when the header is missing or the token is wrong."""
    raise NotImplementedError
