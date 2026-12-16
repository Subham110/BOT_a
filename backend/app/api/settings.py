from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import AppSettings, get_db, utc_now
from app.core.scope import get_workspace_user_id
from app.schemas.common import AppSettingsResponse, AppSettingsUpdate

router = APIRouter(prefix="/settings", tags=["settings"])


async def _get_or_create_settings(db: AsyncSession, user_id: str) -> AppSettings:
    result = await db.execute(select(AppSettings).where(AppSettings.user_id == user_id))
    row = result.scalar_one_or_none()
    if row is None:
        row = AppSettings(user_id=user_id, bot_name=get_settings().bot_default_name, theme="light")
        db.add(row)
        await db.commit()
        await db.refresh(row)
    return row


@router.get("", response_model=AppSettingsResponse)
async def get_app_settings(
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> AppSettingsResponse:
    row = await _get_or_create_settings(db, user_id)
    return AppSettingsResponse(
        user_id=row.user_id,
        bot_name=row.bot_name,
        theme="dark" if row.theme == "dark" else "light",
        confirm_memory_writes=row.confirm_memory_writes,
        updated_at=row.updated_at,
    )


@router.patch("", response_model=AppSettingsResponse)
async def update_app_settings(
    payload: AppSettingsUpdate,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> AppSettingsResponse:
    row = await _get_or_create_settings(db, user_id)
    if payload.bot_name is not None:
        row.bot_name = payload.bot_name.strip()
    if payload.theme is not None:
        row.theme = payload.theme
    if payload.confirm_memory_writes is not None:
        row.confirm_memory_writes = payload.confirm_memory_writes
    row.updated_at = utc_now()
    await db.commit()
    await db.refresh(row)
    return AppSettingsResponse(
        user_id=row.user_id,
        bot_name=row.bot_name,
        theme="dark" if row.theme == "dark" else "light",
        confirm_memory_writes=row.confirm_memory_writes,
        updated_at=row.updated_at,
    )
