"""Reproducible Phase 10 evaluation suite comparing Sarvam + Gemini + Qdrant against saved Faster-Whisper baseline."""

import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.core.database import SessionLocal
from app.services.gemini_service import embed_texts_gemini, generate_gemini_chat
from app.services.knowledge_service import KnowledgeService
from app.services.qdrant_service import check_qdrant_health
from app.services.sarvam_stt_service import transcribe_sarvam_audio
from app.services.sarvam_tts_service import synthesize_sarvam_tts

DATASET_PATH = BACKEND_DIR / "tests" / "fixtures" / "eval_dataset.json"
AUDIO_DIR = BACKEND_DIR / "tests" / "fixtures" / "eval_audio"
WHISPER_BASELINE_PATH = BACKEND_DIR / "tests" / "fixtures" / "whisper_baseline.json"
EVAL_REPORT_PATH = BACKEND_DIR / "tests" / "fixtures" / "evaluation_report.json"


def normalize_words(text: str):
    return [w for w in re.sub(r"[^\w\s]", " ", (text or "").lower()).split() if w]


def word_error_rate(ref: str, hyp: str) -> float:
    r = normalize_words(ref)
    h = normalize_words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[len(r)][len(h)] / len(r), 4)


def proper_noun_accuracy(nouns, hyp: str) -> float:
    if not nouns:
        return 1.0
    h_lower = (hyp or "").lower()
    hits = sum(1 for n in nouns if n.lower() in h_lower)
    return round(hits / len(nouns), 4)


def percentile95(values):
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(0.95 * len(s)) - 1))
    return round(s[idx], 2)


async def run_evaluation():
    report = {
        "whisper_baseline": (
            json.loads(WHISPER_BASELINE_PATH.read_text(encoding="utf-8"))
            if WHISPER_BASELINE_PATH.exists()
            else None
        ),
        "sarvam_stt": {"executed": False},
        "sarvam_tts": {"executed": False},
        "gemini_and_qdrant_rag": {"executed": False},
    }

    items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    # 1. Sarvam STT Evaluation (if SARVAM_API_KEY present)
    if (settings.SARVAM_API_KEY or "").strip():
        stt_rows = []
        stt_lats = []
        with SessionLocal() as db:
            for item in items:
                audio_path = AUDIO_DIR / f"{item['id']}.mp3"
                if not audio_path.exists():
                    continue
                t0 = time.perf_counter()
                out = await transcribe_sarvam_audio(
                    audio_path.read_bytes(),
                    language="Auto",
                    fallback_language=item["language"],
                    db=db,
                )
                lat = round((time.perf_counter() - t0) * 1000.0, 2)
                stt_lats.append(lat)
                hyp = out["text"]
                stt_rows.append(
                    {
                        "id": item["id"],
                        "language": item["language"],
                        "detected_language": out["language"],
                        "wer": word_error_rate(item["reference"], hyp),
                        "proper_noun_accuracy": proper_noun_accuracy(item["proper_nouns"], hyp),
                        "latency_ms": lat,
                        "hypothesis": hyp,
                    }
                )
        if stt_rows:
            report["sarvam_stt"] = {
                "executed": True,
                "model": settings.SARVAM_STT_MODEL,
                "sample_count": len(stt_rows),
                "avg_wer": round(sum(r["wer"] for r in stt_rows) / len(stt_rows), 4),
                "avg_proper_noun_accuracy": round(
                    sum(r["proper_noun_accuracy"] for r in stt_rows) / len(stt_rows), 4
                ),
                "median_latency_ms": round(statistics.median(stt_lats), 2),
                "p95_latency_ms": percentile95(stt_lats),
                "results": stt_rows,
            }

        # 2. Sarvam TTS latency across EN/TE/HI
        tts_lats = []
        for lang, sample in [
            ("English", "Raivada Lokesh holds a B.Tech in Computer Science from GMR Institute of Technology."),
            ("Telugu", "లోకేష్ బీటెక్ కంప్యూటర్ సైన్స్ చదివారు."),
            ("Hindi", "लोकेश ने बीटेक कंप्यूटर साइंस में पढ़ाई की है।"),
        ]:
            t0 = time.perf_counter()
            res = await synthesize_sarvam_tts(sample, language=lang)
            tts_lats.append(round((time.perf_counter() - t0) * 1000.0, 2))
        report["sarvam_tts"] = {
            "executed": True,
            "model": settings.SARVAM_TTS_MODEL,
            "median_latency_ms": round(statistics.median(tts_lats), 2),
            "p95_latency_ms": percentile95(tts_lats),
        }

    # 3. Gemini Embedding + Qdrant Retrieval + Gemini 2.5 Flash LLM Latency
    q_health = await check_qdrant_health()
    if (settings.GEMINI_API_KEY or "").strip():
        t_emb = time.perf_counter()
        vecs = await embed_texts_gemini(["What is Lokesh qualification?"], task_type="RETRIEVAL_QUERY")
        emb_ms = round((time.perf_counter() - t_emb) * 1000.0, 2)

        with SessionLocal() as db:
            t_ret = time.perf_counter()
            total_chunks, matches, mode = await KnowledgeService(db).search_knowledge_hybrid(
                "What is Lokesh qualification?", top_k=4
            )
            ret_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

            ctx = "\n".join(m["content"] for m in matches)
            t_llm = time.perf_counter()
            answer = await generate_gemini_chat(
                system_prompt="Answer concisely using only the retrieved context.",
                context_text=ctx,
                history=[],
                query="What is Lokesh qualification?",
            )
            llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)

        report["gemini_and_qdrant_rag"] = {
            "executed": True,
            "qdrant": q_health,
            "embedding_dim": len(vecs[0]) if vecs else 0,
            "embedding_latency_ms": emb_ms,
            "qdrant_retrieval_latency_ms": ret_ms,
            "retrieval_mode": mode,
            "total_chunks": total_chunks,
            "matches_count": len(matches),
            "llm_latency_ms": llm_ms,
            "sample_answer": answer,
        }
    else:
        report["gemini_and_qdrant_rag"] = {
            "executed": False,
            "qdrant": q_health,
            "reason": "GEMINI_API_KEY not configured",
        }

    EVAL_REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(run_evaluation())
