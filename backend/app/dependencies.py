from collections.abc import AsyncGenerator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.inference_engine import InferenceEngine
from app.db.database import async_session_maker


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_maker() as session:
        yield session


def get_inference_engine(request: Request) -> InferenceEngine | None:
    return getattr(request.app.state, "inference_engine", None)

