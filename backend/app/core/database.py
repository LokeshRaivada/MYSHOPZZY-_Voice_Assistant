"""SQLAlchemy 2.x PostgreSQL engine, session factory, and FastAPI dependencies."""

from collections.abc import Generator
from typing import Any, Dict, Optional

from fastapi import status
from sqlalchemy import MetaData, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings
from app.core.exceptions import AppException

# Deterministic constraint naming convention for Alembic migrations
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base declarative class for all HEITS SQLAlchemy ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def create_db_engine(database_url: Optional[str]) -> Optional[Engine]:
    """Create a SQLAlchemy engine when DATABASE_URL is configured."""
    if not database_url:
        return None

    engine_kwargs: Dict[str, Any] = {
        "echo": settings.DB_ECHO,
        "future": True,
    }

    if database_url.startswith("postgresql"):
        engine_kwargs.update(
            {
                "pool_pre_ping": True,
                "pool_size": settings.DB_POOL_SIZE,
                "max_overflow": settings.DB_MAX_OVERFLOW,
                "connect_args": {"connect_timeout": 2},
            }
        )

    return create_engine(database_url, **engine_kwargs)


engine: Optional[Engine] = create_db_engine(settings.DATABASE_URL)

SessionLocal: Optional[sessionmaker[Session]] = (
    sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)
    if engine is not None
    else None
)


def init_db() -> None:
    """Import ORM models so SQLAlchemy metadata is registered.

    Schema creation and alterations are managed by Alembic migrations
    (`alembic upgrade head`), never by dropping or recreating tables at startup.
    """
    import app.models  # noqa: F401


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding an active SQLAlchemy Session.

    Raises HTTP 503 if DATABASE_URL is not configured or PostgreSQL cannot be reached.
    """
    if SessionLocal is None:
        raise AppException(
            message="Database is not configured. Set DATABASE_URL in backend/.env.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="DATABASE_NOT_CONFIGURED",
        )

    db = SessionLocal()
    try:
        yield db
    except SQLAlchemyError as exc:
        db.rollback()
        raise AppException(
            message="A database operation failed.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="DATABASE_ERROR",
            details=exc.__class__.__name__,
        ) from exc
    finally:
        db.close()


def check_database_connection() -> Dict[str, Any]:
    """Safely probe PostgreSQL connectivity without exposing credentials."""
    if not settings.DATABASE_URL or engine is None:
        return {
            "configured": False,
            "connected": False,
            "status": "not_configured",
            "dialect": None,
            "server_version": None,
            "detail": "DATABASE_URL is not set. Configure PostgreSQL in backend/.env.",
        }

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
            version_value: Optional[str] = None
            if engine.dialect.name == "postgresql":
                version_value = connection.execute(text("SELECT version()")).scalar()
        return {
            "configured": True,
            "connected": True,
            "status": "connected",
            "dialect": engine.dialect.name,
            "server_version": version_value,
            "detail": "PostgreSQL connection verified.",
        }
    except SQLAlchemyError as exc:
        return {
            "configured": True,
            "connected": False,
            "status": "unreachable",
            "dialect": engine.dialect.name if engine is not None else None,
            "server_version": None,
            "detail": f"PostgreSQL connection failed: {exc.__class__.__name__}",
        }
