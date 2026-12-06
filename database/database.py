"""SQLite + SQLAlchemy engine, session factory, and migration-safe initialization."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import get_settings


class Base(DeclarativeBase):
    """Base declarative class for all ORM models."""


def _configure_sqlite_foreign_keys(db_engine: Engine) -> None:
    """Ensure SQLite enforces foreign key constraints and cascade deletes."""
    if db_engine.dialect.name != "sqlite":
        return

    @event.listens_for(db_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine with appropriate SQLite settings."""
    url = database_url or get_settings().DATABASE_URL
    connect_args: dict[str, Any] = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    db_engine = create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=True,
    )
    _configure_sqlite_foreign_keys(db_engine)
    return db_engine


engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def run_migrations(database_url: str | None = None) -> None:
    """Apply Alembic migrations cleanly without dropping existing data."""
    project_root = Path(__file__).resolve().parent.parent
    alembic_ini = project_root / "alembic.ini"
    alembic_cfg = AlembicConfig(str(alembic_ini))
    alembic_cfg.set_main_option("script_location", str(project_root / "database" / "migrations"))
    if database_url:
        alembic_cfg.set_main_option("sqlalchemy.url", database_url)
    else:
        alembic_cfg.set_main_option("sqlalchemy.url", get_settings().DATABASE_URL)
    command.upgrade(alembic_cfg, "head")


def init_db(target_engine: Engine | None = None, use_migrations: bool = True) -> None:
    """Initialize database schema via Alembic migrations or metadata creation."""
    # Ensure all ORM models are registered on Base.metadata
    import database.models  # noqa: F401

    if target_engine is not None:
        if use_migrations:
            run_migrations(str(target_engine.url))
        else:
            Base.metadata.create_all(bind=target_engine)
        return

    if use_migrations:
        run_migrations()
    else:
        Base.metadata.create_all(bind=engine)
