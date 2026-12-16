from fastapi import Header

from app.core.config import get_settings


async def get_workspace_user_id(
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
) -> str:
    """Resolve workspace scope without login/JWT authentication."""
    if x_user_id and x_user_id.strip():
        return x_user_id.strip()[:64]
    return get_settings().default_user_id
