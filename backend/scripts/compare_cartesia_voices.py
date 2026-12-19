"""Generate Cartesia vs Sarvam voice comparison WAV samples and latency/duration metrics.

Usage:
    C:/Python313/python.exe backend/scripts/compare_cartesia_voices.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.services.cartesia_tts_service import (
    CartesiaTtsError,
    get_cartesia_api_key,
    list_cartesia_accents,
    list_cartesia_voices,
    localize_cartesia_voice,
    synthesize_cartesia_tts,
)
from app.services.sarvam_tts_service import prepare_for_speech, synthesize_sarvam_tts
from app.services.telephony.call_audio_service import pcm_to_wav_bytes

OUT_DIR = BACKEND_DIR / "voice_test" / "cartesia"
KATIE_VOICE_ID = "f786b574-daa5-4673-aa0c-cbe3e8534c02"

LINES: Dict[str, str] = {
    "a": "Hello sir, నేను MyShopzzy నుంచి Pooja మాట్లాడుతున్నా. మీరు మా Instagram reel చూసి website కోసం enquiry చేశారు కదా?",
    "b": "అయ్యో, WhatsApp లో రోజూ అన్ని orders అంటే చాలా కష్టమే కదా!",
    "c": "Pro plan year కి one thousand nine hundred ninety-nine rupees, నెలకి దాదాపు one sixty-seven అంతే!",
    "d": "Super Lokesh గారు! రేపు సాయంత్రం ఐదు గంటలకి నేనే call చేసి అన్నీ చూపిస్తా.",
}
LINE_C_SYMBOLS = "Pro plan year కి ₹1,999, నెలకి దాదాపు 167 అంతే!"


def _wav_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate() or 22050
        return round(frames / float(rate), 2)


def _pick_top_indian_female_voices(voices: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for v in voices:
        vid = str(v.get("id") or "").strip()
        if not vid or vid == KATIE_VOICE_ID:
            continue
        name = str(v.get("name") or "")
        desc = str(v.get("description") or "")
        lang = str(v.get("language") or "").lower()
        gender = str(v.get("gender") or "").lower()
        blob = f"{name} {desc} {lang} {v.get('tagline') or ''}".lower()
        is_indian = any(tok in blob for tok in ("telugu", "hindi", "indian", "india", "hyderabad", "bengaluru", "mumbai")) or lang in {"te", "hi"}
        if not is_indian:
            continue
        is_female = gender == "feminine" or gender == "female" or any(
            fn in blob for fn in ("ananya", "divya", "priya", "pooja", "kavya", "sindhu", "ishita", "meera", "aarti", "ria", "neha", "female", "woman", "girl")
        )
        if not is_female and gender in {"masculine", "male"}:
            continue
        score = 0
        if "telugu" in blob or lang == "te":
            score += 50
        if "hindi" in blob or lang == "hi":
            score += 30
        if "indian" in blob or "india" in blob:
            score += 20
        if "conversational" in blob or "customer" in blob or "support" in blob or "sales" in blob or "friendly" in blob or "warm" in blob:
            score += 15
        if is_female:
            score += 25
        scored.append((score, v))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:2]]


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    # Option 1: Current Sarvam Pooja baseline
    if (settings.SARVAM_API_KEY or "").strip():
        for code, text in LINES.items():
            clean = prepare_for_speech(text, language="Telugu")
            res = await synthesize_sarvam_tts(
                clean,
                language="Telugu",
                voice_id=settings.SARVAM_TTS_SPEAKER_TE,
                output_audio_codec="linear16",
                sample_rate=22050,
                pace=float(settings.TELEPHONY_TTS_PACE),
                temperature=float(settings.TELEPHONY_TTS_TEMPERATURE),
                pitch=float(settings.TELEPHONY_TTS_PITCH),
                enable_preprocessing=False,
            )
            wav_bytes = res.audio_bytes if res.audio_bytes[:4] == b"RIFF" else pcm_to_wav_bytes(res.audio_bytes, sample_rate=22050)
            out_path = OUT_DIR / f"opt1_sarvam_pooja_{code}.wav"
            out_path.write_bytes(wav_bytes)
            rows.append(
                {
                    "option": "1. Sarvam Pooja (baseline)",
                    "line": code,
                    "voice_id": settings.SARVAM_TTS_SPEAKER_TE,
                    "ttfa_ms": round(float(res.latency_ms or 0.0), 1),
                    "duration_s": _wav_duration_seconds(out_path),
                    "file": out_path.name,
                }
            )
    else:
        print("SARVAM_API_KEY not set; skipping Option 1.")

    api_key = get_cartesia_api_key(refresh_from_env=True)
    if not api_key:
        print("CARTESIA_API_KEY not found in backend/.env; generated available baseline only.")
        (OUT_DIR / "comparison_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    # Option 2: Cartesia Katie (te)
    options: List[Tuple[str, str, str, bool]] = [
        ("opt2_cartesia_katie", "2. Cartesia Katie (te)", KATIE_VOICE_ID, True),
    ]

    # Option 3: Top 2 Indian female voices from Cartesia /voices (search telugu + indian)
    try:
        merged_voices: Dict[str, Dict[str, Any]] = {}
        for q in (None, "telugu", "indian"):
            for v in await list_cartesia_voices(query=q, limit=100):
                vid = str(v.get("id") or "")
                if vid:
                    merged_voices[vid] = v
        indian_females = _pick_top_indian_female_voices(list(merged_voices.values()))
        for idx, voice_obj in enumerate(indian_females, start=1):
            vid = str(voice_obj.get("id"))
            vname = str(voice_obj.get("name") or vid[:8]).split(" - ")[0].strip()
            safe_slug = "".join(ch for ch in vname.lower() if ch.isalnum() or ch == "_") or f"indian{idx}"
            options.append((f"opt3_indian{idx}_{safe_slug}", f"3.{idx} Cartesia {voice_obj.get('name')} ({voice_obj.get('language') or 'te'})", vid, True))
    except Exception as exc:
        print(f"Failed listing Cartesia Indian voices: {exc}")

    # Option 4: Localize Katie to Telangana Telugu (or Indian English) if supported
    try:
        accents = await list_cartesia_accents(is_localizable=True)
        accent_ids = {str(a.get("id") or ""): a for a in accents if a.get("id")}
        chosen_acc = (
            accent_ids.get("telangana")
            or accent_ids.get("indian-english")
            or next(
                (a for a in accents if any(k in json.dumps(a).lower() for k in ("telugu", "telangana", "indian", "en-in"))),
                None,
            )
        )
        if chosen_acc:
            acc_id = str(chosen_acc.get("id"))
            loc_voice = await localize_cartesia_voice(
                voice_id=KATIE_VOICE_ID,
                name="Pooja Katie Telangana",
                accent=acc_id,
                original_speaker_gender="female",
                language=str(chosen_acc.get("language") or "te"),
                description="Localized MyShopzzy Telangana Telugu sales voice",
            )
            loc_id = str(loc_voice.get("id") or "")
            if loc_id:
                options.append(("opt4_katie_localized", f"4. Katie Localized ({acc_id})", loc_id, True))
        else:
            print("No Indian/Telugu localizable accent found in /accents.")
    except Exception as exc:
        print(f"Option 4 /voices/localize unavailable on this plan or skipped: {exc}")

    for slug, label, vid, _ in options:
        for code, text in LINES.items():
            try:
                res = await synthesize_cartesia_tts(
                    text,
                    language="Telugu",
                    voice_id=vid,
                    model=settings.CARTESIA_MODEL,
                    language_code=settings.CARTESIA_LANGUAGE,
                    output_format="wav",
                    sample_rate=22050,
                    prepare_text=False,
                    use_cache=False,
                )
                out_path = OUT_DIR / f"{slug}_{code}.wav"
                out_path.write_bytes(res.audio_bytes)
                rows.append(
                    {
                        "option": label,
                        "line": code,
                        "voice_id": vid,
                        "ttfa_ms": res.first_audio_ms,
                        "duration_s": _wav_duration_seconds(out_path),
                        "file": out_path.name,
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "option": label,
                        "line": code,
                        "voice_id": vid,
                        "ttfa_ms": None,
                        "duration_s": None,
                        "error": str(exc),
                    }
                )

    # Number format comparison on line c: "₹1,999, నెలకి దాదాపు 167" vs word-spelled
    try:
        res_sym = await synthesize_cartesia_tts(
            LINE_C_SYMBOLS,
            language="Telugu",
            voice_id=KATIE_VOICE_ID,
            model=settings.CARTESIA_MODEL,
            language_code=settings.CARTESIA_LANGUAGE,
            output_format="wav",
            sample_rate=22050,
            prepare_text=False,
            use_cache=False,
        )
        sym_path = OUT_DIR / "opt2_cartie_c_symbols_1999.wav"
        sym_path.write_bytes(res_sym.audio_bytes)
        rows.append(
            {
                "option": "Number test: Katie digits ₹1,999 & 167",
                "line": "c_digits",
                "voice_id": KATIE_VOICE_ID,
                "ttfa_ms": res_sym.first_audio_ms,
                "duration_s": _wav_duration_seconds(sym_path),
                "file": sym_path.name,
            }
        )
    except Exception as exc:
        print(f"Digits number test failed: {exc}")

    (OUT_DIR / "comparison_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
