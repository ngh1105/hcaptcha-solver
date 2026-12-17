from __future__ import annotations

from solver.config import Settings


def verify_client_key(client_key: str, settings: Settings) -> tuple[bool, str | None, str | None]:
    if not settings.api_keys:
        return True, None, None
    if client_key in settings.api_keys:
        return True, None, None
    return False, "ERROR_KEY_DOES_NOT_EXIST", "Invalid clientKey"
