from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from app.db.models import Base


def build_engine(database_url: str) -> AsyncEngine:
    if database_url.startswith("sqlite"):
        if ":memory:" in database_url or database_url.endswith("://"):
            # In-memory SQLite lives per connection: share a single one.
            return create_async_engine(
                database_url, poolclass=StaticPool, connect_args={"check_same_thread": False}
            )
        # File-backed SQLite: wait (instead of failing with "database is locked") when
        # a concurrent request holds the write lock.
        return create_async_engine(database_url, connect_args={"timeout": 30})
    return create_async_engine(database_url, pool_pre_ping=True, pool_size=10, max_overflow=10)


def build_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def create_all(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
