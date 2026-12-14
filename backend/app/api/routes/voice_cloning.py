"""Admin-protected REST routes for Sarvam Instant Voice Cloning and saved profiles."""

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.config import settings as app_config
from app.core.database import get_db
from app.core.exceptions import AppException
from app.models.user import User
from app.models.voice_profile import VoiceProfile
from app.repositories.voice_profile_repository import VoiceProfileRepository
from app.schemas.voice_cloning import (
    VoiceCloningStatusResponse,
    VoiceCloningTestRequest,
    VoiceProfileActionResponse,
    VoiceProfileActivationRequest,
    VoiceProfileCreateResponse,
    VoiceProfileDeleteResponse,
    VoiceProfileListResponse,
    VoiceProfileOut,
)
from app.services.settings_service import SettingsService
from app.services.voice_cloning_service import (
    VoiceCloningError,
    create_cloned_voice,
    delete_cloned_voice,
    get_voice_cloning_status,
    resolve_cloning_pace,
    synthesize_cloned_speech,
)

router = APIRouter(
    prefix="/voice-cloning",
    tags=["Voice Cloning"],
    dependencies=[Depends(require_admin)],
)


def _get_profile_or_404(repo: VoiceProfileRepository, profile_id: UUID) -> VoiceProfile:
    profile = repo.get_by_id(profile_id)
    if profile is None:
        raise AppException(
            message="Voice profile not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="VOICE_PROFILE_NOT_FOUND",
        )
    return profile


@router.get(
    "/status",
    response_model=VoiceCloningStatusResponse,
    summary="Get Voice Cloning Readiness & Active Personal Voice",
)
async def get_voice_cloning_status_endpoint(
    db: Session = Depends(get_db),
) -> VoiceCloningStatusResponse:
    repo = VoiceProfileRepository(db)
    active = repo.get_active()
    details = get_voice_cloning_status()
    return VoiceCloningStatusResponse(
        cloning_ready=bool(details.get("ready")),
        details=details,
        active_profile=VoiceProfileOut.model_validate(active) if active else None,
    )


@router.get(
    "/profiles",
    response_model=VoiceProfileListResponse,
    summary="List Saved Personal Cloned Voice Profiles",
)
async def list_voice_profiles_endpoint(
    db: Session = Depends(get_db),
) -> VoiceProfileListResponse:
    repo = VoiceProfileRepository(db)
    rows = repo.list_all()
    active = next((r for r in rows if r.is_active), None)
    return VoiceProfileListResponse(
        active_voice_id=active.provider_voice_id if active else None,
        total=len(rows),
        items=[VoiceProfileOut.model_validate(r) for r in rows],
    )


@router.post(
    "/profiles",
    response_model=VoiceProfileCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create & Save a Cloned Personal Voice (Admin + Consent Required)",
)
async def create_voice_profile_endpoint(
    file: UploadFile = File(...),
    voice_name: str = Form(...),
    language: str = Form("English"),
    consent_confirmed: bool = Form(False),
    activate_immediately: bool = Form(True),
    style: Optional[str] = Form("conversational"),
    gender: Optional[str] = Form(None),
    remove_background_noise: bool = Form(True),
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> VoiceProfileCreateResponse:
    if not consent_confirmed:
        raise AppException(
            message="Explicit voice ownership and consent confirmation is required before cloning.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="CONSENT_REQUIRED",
        )

    audio_bytes = await file.read()
    try:
        created = await create_cloned_voice(
            audio_bytes,
            voice_name=voice_name,
            language=language,
            filename=file.filename,
            content_type=file.content_type,
            style=style,
            gender=gender,
            remove_background_noise=remove_background_noise,
        )
    except VoiceCloningError as exc:
        raise AppException(
            message=exc.message,
            status_code=exc.status_code,
            code=exc.code,
        ) from exc

    repo = VoiceProfileRepository(db)
    existing = repo.get_by_provider_voice_id(created.voice_id)
    if existing is not None:
        profile = existing
    else:
        profile = repo.create(
            VoiceProfile(
                voice_name=created.voice_name,
                provider="sarvam_voice_cloning",
                provider_voice_id=created.voice_id,
                reference_language=created.reference_language,
                status=created.status,
                is_active=False,
            )
        )

    if activate_immediately:
        profile = repo.set_active(profile, True)

    return VoiceProfileCreateResponse(
        profile=VoiceProfileOut.model_validate(profile),
        reference_text=created.reference_text,
        background_noise_removed=created.background_noise_removed,
        latency_ms=created.latency_ms,
    )


@router.post(
    "/profiles/{profile_id}/activate",
    response_model=VoiceProfileActionResponse,
    summary="Activate or Deactivate a Saved Personal Voice Profile",
)
async def activate_voice_profile_endpoint(
    profile_id: UUID,
    payload: VoiceProfileActivationRequest,
    db: Session = Depends(get_db),
) -> VoiceProfileActionResponse:
    repo = VoiceProfileRepository(db)
    profile = _get_profile_or_404(repo, profile_id)
    updated = repo.set_active(profile, payload.is_active)
    return VoiceProfileActionResponse(profile=VoiceProfileOut.model_validate(updated))


@router.post(
    "/profiles/{profile_id}/test",
    summary="Generate Sample Speech Audio Using a Saved Cloned Voice",
)
async def test_voice_profile_endpoint(
    profile_id: UUID,
    payload: VoiceCloningTestRequest,
    db: Session = Depends(get_db),
) -> Response:
    repo = VoiceProfileRepository(db)
    profile = _get_profile_or_404(repo, profile_id)
    configured_pace = float(getattr(SettingsService(db).get_or_create_default(), "speech_pace", 1.2))
    effective_pace = resolve_cloning_pace(payload.pace if payload.pace is not None else configured_pace)
    try:
        result = await synthesize_cloned_speech(
            payload.text,
            voice_id=profile.provider_voice_id,
            language=payload.language,
            output_audio_codec=payload.output_audio_codec,
            pace=effective_pace,
        )
    except VoiceCloningError as exc:
        raise AppException(
            message=exc.message,
            status_code=exc.status_code,
            code=exc.code,
        ) from exc

    return Response(
        content=result.audio_bytes,
        media_type=result.media_type,
        headers={
            "X-TTS-Provider": result.provider,
            "X-Voice-Id": result.voice_id,
            "X-Voice-Language": result.language_code,
            "X-Voice-Sample-Rate": str(result.sample_rate),
            "X-Voice-Pace": str(effective_pace),
        },
    )


@router.delete(
    "/profiles/{profile_id}",
    response_model=VoiceProfileDeleteResponse,
    summary="Delete a Saved Cloned Voice Profile",
)
async def delete_voice_profile_endpoint(
    profile_id: UUID,
    db: Session = Depends(get_db),
) -> VoiceProfileDeleteResponse:
    repo = VoiceProfileRepository(db)
    profile = _get_profile_or_404(repo, profile_id)
    provider_voice_id = profile.provider_voice_id

    if (app_config.SARVAM_API_KEY or "").strip():
        try:
            await delete_cloned_voice(provider_voice_id)
        except VoiceCloningError as exc:
            # Allow deletion of stale/orphaned records when Sarvam returns 404/already removed
            if exc.status_code != 404:
                raise AppException(
                    message=exc.message,
                    status_code=exc.status_code,
                    code=exc.code,
                ) from exc

    repo.delete(profile)
    return VoiceProfileDeleteResponse(
        deleted_id=profile_id,
        provider_voice_id=provider_voice_id,
    )
