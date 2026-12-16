import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import Project, get_db, utc_now
from app.core.redis_client import RedisCache, rate_limit_dependency
from app.core.scope import get_workspace_user_id
from app.memory.qdrant_memory import delete_project_memories
from app.rag.qdrant_store import delete_project_vectors
from app.rag.retriever import retrieve_project_chunks
from app.schemas.project import ProjectCreate, ProjectRead, ProjectUpdate
from app.schemas.rag import RagSearchRequest, RagSearchResponse

router = APIRouter(prefix="/projects", tags=["projects"], dependencies=[Depends(rate_limit_dependency)])


async def get_owned_project(db: AsyncSession, project_id: str, user_id: str) -> Project:
    result = await db.execute(
        select(Project).where(Project.id == project_id, Project.user_id == user_id)
    )
    project = result.scalar_one_or_none()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return project


@router.post("", response_model=ProjectRead, status_code=status.HTTP_201_CREATED)
async def create_project(
    payload: ProjectCreate,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> Project:
    project = Project(
        user_id=user_id,
        name=payload.name.strip(),
        domain=payload.domain,
        description=payload.description.strip(),
    )
    db.add(project)
    await db.commit()
    await db.refresh(project)
    return project


@router.get("", response_model=list[ProjectRead])
async def list_projects(
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> list[Project]:
    result = await db.execute(
        select(Project).where(Project.user_id == user_id).order_by(Project.created_at.asc())
    )
    return list(result.scalars().all())


@router.get("/{project_id}", response_model=ProjectRead)
async def get_project(
    project_id: str,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> Project:
    return await get_owned_project(db, project_id, user_id)


@router.patch("/{project_id}", response_model=ProjectRead)
async def update_project(
    project_id: str,
    payload: ProjectUpdate,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> Project:
    project = await get_owned_project(db, project_id, user_id)
    if payload.name is not None:
        project.name = payload.name.strip()
    if payload.domain is not None:
        project.domain = payload.domain
    if payload.description is not None:
        project.description = payload.description.strip()
    project.updated_at = utc_now()
    await db.commit()
    await db.refresh(project)
    return project


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(
    project_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> None:
    project = await get_owned_project(db, project_id, user_id)
    await delete_project_vectors(request.app.state.qdrant, user_id, project_id)
    await delete_project_memories(qdrant=request.app.state.qdrant, user_id=user_id, project_id=project_id)
    await RedisCache(request.app.state.redis).invalidate_prefix(f"rag:{user_id}:{project_id}:")

    upload_dir = Path(get_settings().upload_dir) / user_id / project_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)

    await db.delete(project)
    await db.commit()


@router.post("/{project_id}/rag/search", response_model=RagSearchResponse)
async def search_project_knowledge(
    project_id: str,
    payload: RagSearchRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user_id: str = Depends(get_workspace_user_id),
) -> RagSearchResponse:
    await get_owned_project(db, project_id, user_id)
    cache = RedisCache(request.app.state.redis)
    return await retrieve_project_chunks(
        qdrant=request.app.state.qdrant,
        cache=cache,
        user_id=user_id,
        project_id=project_id,
        query=payload.query,
        domain=payload.domain,
        top_k=payload.top_k,
    )
