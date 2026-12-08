"""Application settings SQLAlchemy repository."""

from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.application_setting import ApplicationSetting
from app.repositories.base import BaseRepository


class SettingsRepository(BaseRepository):
    """Database persistence for ApplicationSetting rows."""

    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def get_by_key(self, setting_key: str = "default") -> Optional[ApplicationSetting]:
        stmt = select(ApplicationSetting).where(
            ApplicationSetting.setting_key == setting_key
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def create(self, setting: ApplicationSetting) -> ApplicationSetting:
        self.db.add(setting)
        self.db.commit()
        self.db.refresh(setting)
        return setting

    def update(self, setting: ApplicationSetting, updates: dict) -> ApplicationSetting:
        for field, value in updates.items():
            setattr(setting, field, value)
        self.db.add(setting)
        self.db.commit()
        self.db.refresh(setting)
        return setting
