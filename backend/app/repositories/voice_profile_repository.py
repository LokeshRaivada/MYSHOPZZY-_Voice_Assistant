"""SQLAlchemy repository for persisted personal VoiceProfile records."""

from typing import List, Optional
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.voice_profile import VoiceProfile
from app.repositories.base import BaseRepository


class VoiceProfileRepository(BaseRepository):
    """Database persistence for personal cloned voice profiles."""

    def __init__(self, db: Session) -> None:
        super().__init__(db)

    def list_all(self) -> List[VoiceProfile]:
        stmt = select(VoiceProfile).order_by(
            VoiceProfile.is_active.desc(),
            VoiceProfile.created_at.desc(),
        )
        return list(self.db.execute(stmt).scalars().all())

    def get_by_id(self, profile_id: UUID) -> Optional[VoiceProfile]:
        stmt = select(VoiceProfile).where(VoiceProfile.id == profile_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_provider_voice_id(self, provider_voice_id: str) -> Optional[VoiceProfile]:
        stmt = select(VoiceProfile).where(
            VoiceProfile.provider_voice_id == provider_voice_id
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def get_active(self) -> Optional[VoiceProfile]:
        stmt = select(VoiceProfile).where(VoiceProfile.is_active.is_(True))
        return self.db.execute(stmt).scalars().first()

    def create(self, profile: VoiceProfile) -> VoiceProfile:
        self.db.add(profile)
        self.db.commit()
        self.db.refresh(profile)
        self._invalidate_clone_cache()
        return profile

    def _invalidate_clone_cache(self) -> None:
        try:
            from app.services.sarvam_tts_service import invalidate_active_cloned_voice_cache

            invalidate_active_cloned_voice_cache()
        except Exception:
            pass

    def set_active(self, profile: VoiceProfile, is_active: bool) -> VoiceProfile:
        """Activate one personal voice profile (deactivating others) or deactivate it."""
        if is_active:
            self.db.execute(update(VoiceProfile).values(is_active=False))
        profile.is_active = is_active
        self.db.add(profile)
        self.db.commit()
        self.db.refresh(profile)
        self._invalidate_clone_cache()
        return profile

    def delete(self, profile: VoiceProfile) -> None:
        self.db.delete(profile)
        self.db.commit()
        self._invalidate_clone_cache()
