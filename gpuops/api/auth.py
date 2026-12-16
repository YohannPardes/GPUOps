"""Node agents authenticate with the collector token as a Bearer header."""

import secrets

from fastapi import Header, HTTPException, status

from gpuops.api.services import Svc


def require_node_token(services: Svc, authorization: str | None = Header(default=None)) -> None:
    """401 when the header is missing or the token is wrong."""
    expected = f"Bearer {services.node_token}"
    if authorization is None or not secrets.compare_digest(authorization.encode(), expected.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "a valid node token is required")
