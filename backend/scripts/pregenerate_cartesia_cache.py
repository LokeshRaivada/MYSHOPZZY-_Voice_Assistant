"""Pre-generate and disk-cache all deterministic call audio clips in Cartesia Katie's voice.

Usage:
    C:/Python313/python.exe backend/scripts/pregenerate_cartesia_cache.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.services.cartesia_tts_service import (
    collect_prewarm_clips_for_voice,
    pregenerate_cartesia_voice_cache,
)


async def main() -> None:
    clips = collect_prewarm_clips_for_voice()
    print(f"Preparing {len(clips)} unique clips for voice={settings.CARTESIA_VOICE_ID} model={settings.CARTESIA_MODEL}...")
    summary = await pregenerate_cartesia_voice_cache(
        voice_id=settings.CARTESIA_VOICE_ID,
        model=settings.CARTESIA_MODEL,
        force_regenerate=False,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
