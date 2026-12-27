"""Service-to-service authentication for /internal/v1/* routes."""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, status

from app.config import settings


async def require_internal_token(
    x_internal_token: str | None = Header(default=None, alias="X-Internal-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    expected = settings.internal_api_token
    if not expected:
        # Dev mode when no token configured
        return

    provided = x_internal_token
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()

    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": {
                    "code": "UNAUTHORIZED",
                    "message": "Invalid or missing internal service token",
                }
            },
        )
