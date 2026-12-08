"""Base repository pattern prepared for SQLAlchemy CRUD operations."""

from typing import Optional
from sqlalchemy.orm import Session


class BaseRepository:
    """Lightweight base repository holding an optional SQLAlchemy Session."""

    def __init__(self, db: Optional[Session] = None) -> None:
        self.db = db
