"""API-key authentication."""

import secrets
from typing import Annotated

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from docaudit.api.deps import ServicesDep

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(
    key: Annotated[str | None, Security(api_key_header)],
    services: ServicesDep,
) -> None:
    """Let the request through only with the right key in ``X-API-Key``.

    * With no ``settings.api_key`` configured, auth is off and every request passes.
    * A missing or wrong key gets ``401`` with ``WWW-Authenticate: ApiKey``. The response doesn't
      say which of the two it was.
    * Keys are compared with ``secrets.compare_digest``: ``==`` stops at the first different
      character, and how long it takes tells an attacker how many characters were right.
    """
    expected_key = services.settings.api_key
    if expected_key is None:
        return
    if key is None or not secrets.compare_digest(key, expected_key.get_secret_value()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
