import os
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.projects import get_owned_project
from app.core.config import get_settings
from app.core.database import IngestedFile, get_db
from app.core.redis_client import RedisCache, rate_limit_dependency
from app.core.scope import get_workspace_user_id
from app.ingestion.pipeline import get_file_progress, process_file_ingestion, set_file_progress
from app.ingestion.validator import validate_and_read_upload
from app.rag.qdrant_store import delete_file_vectors
from app.schemas.common import DomainType
from app.schemas.file import FileRead, FileStatusResponse

router = APIRouter(tags=["files"])


@router.post(
    "/projects/{project_id}/files",
    response_model=FileRead,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rate_limit_dependency)],
)
async def upload_project_file(
    project_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    file: UploadFile = File(...),
    domain: DomainType | None = Form(default=None),
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> IngestedFile:
    project = await get_owned_project(db, project_id, user_id)
    safe_name, ext, data = await validate_and_read_upload(file)

    file_id = str(uuid4())
    settings = get_settings()
    target_dir = Path(settings.upload_dir) / user_id / project_id
    target_dir.mkdir(parents=True, exist_ok=True)
    storage_path = target_dir / f"{file_id}_{safe_name}"
    storage_path.write_bytes(data)

    record = IngestedFile(
        id=file_id,
        project_id=project_id,
        user_id=user_id,
        file_name=safe_name,
        content_type=file.content_type or "application/octet-stream",
        file_ext=ext,
        size_bytes=len(data),
        storage_path=str(storage_path),
        domain=domain or project.domain or "general",
        status="queued",
    )
    db.add(record)
    await db.commit()
    await db.refresh(record)
    await set_file_progress(request.app.state.redis, record.id, 0, "queued")

    if os.getenv("VERCEL") == "1":
        # Serverless runtimes can freeze after returning HTTP 202, so ingest before replying.
        await process_file_ingestion(record.id, request.app.state.qdrant, request.app.state.redis)
        await db.refresh(record)
        pct, stage = await get_file_progress(request.app.state.redis, record.id, record.status)
    else:
        background_tasks.add_task(process_file_ingestion, record.id, request.app.state.qdrant, request.app.state.redis)
        pct, stage = 0, "queued"

    return FileRead(
        id=record.id,
        project_id=record.project_id,
        user_id=record.user_id,
        file_name=record.file_name,
        content_type=record.content_type,
        file_ext=record.file_ext,
        size_bytes=record.size_bytes,
        domain=record.domain,
        status=record.status,
        progress=pct,
        stage=stage,
        chunk_count=record.chunk_count,
        injection_flagged=record.injection_flagged,
        error_message=record.error_message,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@router.get("/projects/{project_id}/files", response_model=list[FileRead])
async def list_project_files(
    project_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> list[FileRead]:
    await get_owned_project(db, project_id, user_id)
    result = await db.execute(
        select(IngestedFile)
        .where(IngestedFile.project_id == project_id, IngestedFile.user_id == user_id)
        .order_by(IngestedFile.created_at.desc())
    )
    out: list[FileRead] = []
    for rec in result.scalars().all():
        pct, stage = await get_file_progress(request.app.state.redis, rec.id, rec.status)
        out.append(
            FileRead(
                id=rec.id,
                project_id=rec.project_id,
                user_id=rec.user_id,
                file_name=rec.file_name,
                content_type=rec.content_type,
                file_ext=rec.file_ext,
                size_bytes=rec.size_bytes,
                domain=rec.domain,
                status=rec.status,
                progress=pct,
                stage=stage,
                chunk_count=rec.chunk_count,
                injection_flagged=rec.injection_flagged,
                error_message=rec.error_message,
                created_at=rec.created_at,
                updated_at=rec.updated_at,
            )
        )
    return out


@router.get("/files/{file_id}/status", response_model=FileStatusResponse)
async def get_file_status(
    file_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> FileStatusResponse:
    result = await db.execute(
        select(IngestedFile).where(IngestedFile.id == file_id, IngestedFile.user_id == user_id)
    )
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found.")
    pct, stage = await get_file_progress(request.app.state.redis, record.id, record.status)
    return FileStatusResponse(
        id=record.id,
        file_name=record.file_name,
        status=record.status,
        progress=pct,
        stage=stage,
        chunk_count=record.chunk_count,
        injection_flagged=record.injection_flagged,
        error_message=record.error_message,
        updated_at=record.updated_at,
    )


@router.post("/files/{file_id}/retry", response_model=FileStatusResponse, status_code=status.HTTP_202_ACCEPTED)
async def retry_file_ingestion(
    file_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> FileStatusResponse:
    result = await db.execute(
        select(IngestedFile).where(IngestedFile.id == file_id, IngestedFile.user_id == user_id)
    )
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found.")
    if not Path(record.storage_path).exists():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Source file is missing; please re-upload.")

    record.status = "queued"
    record.error_message = None
    await db.commit()
    await db.refresh(record)
    await set_file_progress(request.app.state.redis, record.id, 0, "queued")

    background_tasks.add_task(process_file_ingestion, record.id, request.app.state.qdrant, request.app.state.redis)
    return FileStatusResponse(
        id=record.id,
        file_name=record.file_name,
        status=record.status,
        progress=0,
        stage="queued",
        chunk_count=record.chunk_count,
        injection_flagged=record.injection_flagged,
        error_message=record.error_message,
        updated_at=record.updated_at,
    )


@router.delete("/files/{file_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_file(
    file_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> None:
    result = await db.execute(
        select(IngestedFile).where(IngestedFile.id == file_id, IngestedFile.user_id == user_id)
    )
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found.")

    await delete_file_vectors(request.app.state.qdrant, user_id, record.project_id, record.id)
    await RedisCache(request.app.state.redis).invalidate_prefix(f"rag:{user_id}:{record.project_id}:")

    disk_path = Path(record.storage_path)
    if disk_path.exists():
        disk_path.unlink(missing_ok=True)

    await db.delete(record)
    await db.commit()
