"""Automated conversation tests enforcing unified call_state, buying signals, Telugu hygiene, and no duplicate STT."""

import asyncio
from datetime import datetime
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.core.database import Base  # noqa: E402
from app.models.document_chunk import DocumentChunk  # noqa: E402
from app.models.knowledge_document import KnowledgeDocument  # noqa: E402
from app.services import knowledge_service as kb_mod  # noqa: E402
from app.services import sarvam_stt_service as stt_mod  # noqa: E402
from app.services import sarvam_tts_service as tts_mod  # noqa: E402
from app.services import voice_orchestrator as orch_mod  # noqa: E402


def _make_seeded_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)
    db = SessionLocal()
    doc = KnowledgeDocument(
        id=uuid.uuid4(),
        name="MYSHOPZZY.docx",
        document_title="MyShopzzy Knowledge Base",
        file_type="DOCX",
        file_size_bytes=1024,
        processing_status="indexed",
        chunk_count=2,
    )
    db.add(doc)
    db.flush()
    db.add_all([
        DocumentChunk(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=0,
            page_number=1,
            content=(
                "KB_TOPIC: Order Dashboard & Features\n"
                "Spoken Summary: Orders from your store come into one clean dashboard so you never search WhatsApp chats, with weight variants like 500 g and 1 kg, bulk Excel upload, and Shiprocket shipping."
            ),
            token_count=35,
        ),
        DocumentChunk(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=1,
            page_number=2,
            content=(
                "KB_TOPIC: Pricing Plans\n"
                "Spoken Summary: Pro Plan is 1,999 rupees per year for online store creation and basic e-commerce operations. Advance Plan is 2,999 rupees per year for additional growing business capabilities. International Plan is 9,599 rupees per year."
            ),
            token_count=40,
        ),
    ])
    db.commit()
    kb_mod._invalidate_knowledge_caches()
    return db, engine


def _new_call_memory() -> Dict[str, Any]:
    return {
        "stage": 1,
        "force_stage_machine": True,
        "awaiting_callback_time": False,
        "demo_state": "idle",
        "demo_offered": False,
        "features_explained_count": 0,
        "demo_booking": {},
        "customer_phone": None,
        "used_reactions": [],
        "used_fillers": [],
        "used_questions": [],
        "last_filler_turn": -3,
        "explain_parts_covered": [],
        "call_state": {
            "demo_status": "not_offered",
            "demo_datetime": None,
            "plan_interest": "none",
            "purchase_intent": "none",
            "name": None,
            "phone_confirmed": False,
            "last_question_asked": None,
            "call_language": "Telugu",
        },
    }


async def _run_turn(
    db: Session,
    *,
    query: str,
    history: List[Dict[str, str]],
    call_memory: Dict[str, Any],
    fallback_language: str = "Telugu",
) -> Dict[str, Any]:
    reply_chunks: List[str] = []
    complete_ev: Dict[str, Any] = {}
    async for ev in orch_mod.stream_assistant_response(
        db,
        query=query,
        history=history,
        language_override="Auto",
        fallback_language=fallback_language,
        channel="telephone",
        call_memory=call_memory,
        skip_llm_profile_extract=True,
    ):
        if ev.get("event") == "delta" and ev.get("text"):
            reply_chunks.append(ev["text"])
        elif ev.get("event") == "complete":
            complete_ev = ev
    reply = (complete_ev.get("text") or "".join(reply_chunks)).strip()
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": reply})
    return {
        "user": query,
        "reply": reply,
        "stage_label": complete_ev.get("stage_label"),
        "language": complete_ev.get("language"),
        "call_state": complete_ev.get("call_state") or call_memory.get("call_state"),
        "call_ended": bool(complete_ev.get("call_ended")),
    }


def _assert_voice_invariants(turns: List[Dict[str, Any]], caller_spoke_telugu: bool = True) -> None:
    """Verify mandatory call_state, language, no-repeat, and digit invariants across every turn."""
    saw_accepted_or_booked = False
    saw_ready_to_buy = False
    name_asks = 0

    for idx, t in enumerate(turns):
        reply = t["reply"]
        st = t.get("call_state") or {}
        stage_lbl = str(t.get("stage_label") or "")

        # 1. No raw subscription price digits, no 'మరియు', no 'మైషాప్‌జీ', no internal view jargon
        assert not re.search(r"(?:1,?999|2,?999|9,?599|₹)", reply), f"Raw price digit found in turn {idx}: {reply}"
        assert "మరియు" not in reply, f"Bookish 'మరియు' found in turn {idx}: {reply}"
        assert "మైషాప్" not in reply, f"Telugu transliteration 'మైషాప్‌జీ' found in turn {idx}: {reply}"
        assert "classic" not in reply.lower() and "table view" not in reply.lower(), f"Jargon found in turn {idx}: {reply}"

        # 2. Never reply in pure English when caller speaks Telugu
        if caller_spoke_telugu:
            assert "if you'd like, our team can show" not in reply.lower(), f"English fallback leaked in turn {idx}: {reply}"
            assert t.get("language") != "English", f"Switched to English mid-Telugu call in turn {idx}: {reply}"

        # 3. Never offer demo again once accepted or booked
        if saw_accepted_or_booked:
            assert stage_lbl != "DEMO_OFFER", f"Demo re-offered after accepted/booked at turn {idx}: {reply}"
            assert not re.search(r"(?:demo\s*చూపిస్తాం|arrange\s*చేయమంటారా|shall\s+i\s+arrange|చూస్తారా\s*sir)", reply, re.I), (
                f"Demo re-offered in text after accepted/booked at turn {idx}: {reply}"
            )
        if st.get("demo_status") in {"accepted", "booked"} or stage_lbl in {"BUYING_SIGNAL_READY", "DEMO_STEP_1_DAY", "DEMO_STEP_5_REPEAT_BOOKING"}:
            saw_accepted_or_booked = True

        # 4. Never repeat price after ready_to_buy
        if saw_ready_to_buy and "price" not in t["user"].lower():
            assert "nineteen ninety" not in reply.lower() and "nine hundred ninety-nine" not in reply.lower(), (
                f"Price repeated after ready_to_buy at turn {idx}: {reply}"
            )
        if st.get("purchase_intent") == "ready_to_buy":
            saw_ready_to_buy = True

        # 5. Name asked at most once
        if "మీ పేరు ఏంటి" in reply:
            name_asks += 1
        assert name_asks <= 1, f"Asked name more than once in turn {idx}: {reply}"


def test_scripted_conversations_a_to_e_and_stt_prep(tmp_path, monkeypatch):
    from app.services import qdrant_service as qdrant_module

    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant_conv"))
    db, engine = _make_seeded_session()
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(orch_mod.settings, "GEMINI_MODEL", "gemini-3.5-flash-lite")

    async def fake_stream_gemini(**kwargs):
        sys_p = kwargs.get("system_prompt") or ""
        q = (kwargs.get("query") or "").lower()
        if "GOAL_SOLUTION" in sys_p or "50 orders" in q or "యాభై" in q:
            yield "అవును sir, మీ 50 orders అన్నీ ఒకే dashboard లో కనిపిస్తాయి sir, WhatsApp లో వెతకాల్సిన పని ఉండదు."
            return
        if "GOAL_DISCOVER_WEBSITE" in sys_p:
            yield "మీకు website ఉందా sir?"
            return
        if "GOAL_DISCOVER_CHANNELS" in sys_p:
            yield "Orders ఇప్పుడు ఎలా తీసుకుంటున్నారు sir?"
            return
        if "GOAL_DISCOVER_PROBLEM" in sys_p:
            yield "రోజుకి ఎన్ని orders వస్తాయి?"
            return
        if "charge" in q or "free నా" in q:
            yield "Demo పూర్తిగా free sir, ఎలాంటి charge ఉండదు."
            return
        if "features" in q:
            yield "MyShopzzy లో 500 g, 1 kg weight variants, ఒకే order dashboard, ఇంకా Shiprocket delivery ఉంటాయి sir."
            return
        yield "అవును sir, అలాగే చెప్తాను."

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", fake_stream_gemini)

    try:
        # Scenario (a): Full vegetable shop -> WhatsApp discovery before pitch -> price -> features -> buying signal -> booking -> goodbye
        async def run_scenario_a():
            mem = _new_call_memory()
            hist: List[Dict[str, str]] = [{"role": "assistant", "content": "Hello sir, నేను MyShopzzy నుంచి Tarun మాట్లాడుతున్నా."}]
            script = [
                "హలో చెప్పండి",
                "హా చెప్పండి",
                "మాది vegetable shop అండి",
                "లేదండి, website లేదు",
                "WhatsApp ద్వారా తీసుకుంటాను, రోజూ ఒక యాభై orders వస్తాయి, అన్నీ manage చేయడానికి time పోతుంది",
                "దీని price ఎంత?",
                "Okay, features ఏంటి?",
                "ఈ plan నాకు నచ్చింది",
                "రేపు సాయంత్రం 5",
                "Lokesh",
                "9876543210",
                "Thank you",
            ]
            turns = []
            for msg in script:
                turns.append(await _run_turn(db, query=msg, history=hist, call_memory=mem))
            _assert_voice_invariants(turns, caller_spoke_telugu=True)
            assert turns[3]["stage_label"] in {"GOAL_DISCOVER_CHANNELS", "GOAL_DISCOVER_PROBLEM"}
            assert "dashboard" in turns[4]["reply"].lower()
            assert "one thousand nine hundred ninety-nine" in turns[5]["reply"].lower()
            assert turns[7]["stage_label"] == "BUYING_SIGNAL_READY"
            assert "Setup, payment details" in turns[7]["reply"]
            assert turns[10]["stage_label"] == "DEMO_STEP_5_REPEAT_BOOKING"
            assert "Lokesh గారు" in turns[10]["reply"] and "నేనే call చేసి demo చూపిస్తా" in turns[10]["reply"]
            assert turns[11]["stage_label"] == "DEMO_STEP_6_END" and turns[11]["call_ended"] is True
            assert mem["call_state"]["demo_status"] == "booked"
            assert mem["call_state"]["plan_interest"] == "pro"
            assert mem["call_state"]["purchase_intent"] == "ready_to_buy"

        # Scenario (b): Direct buying signal ("Pro plan నచ్చింది, continue అవుదాం" & "Pro తో continue అవుదామా?")
        async def run_scenario_b():
            for phrase in ("Pro plan నచ్చింది, continue అవుదాం", "Pro తో continue అవుదామా?"):
                mem = _new_call_memory()
                mem["stage"] = 6
                mem["call_state"]["demo_status"] = "offered"
                mem["demo_state"] = "offered"
                mem["features_explained_count"] = 1
                hist: List[Dict[str, str]] = []
                t1 = await _run_turn(db, query=phrase, history=hist, call_memory=mem)
                t2 = await _run_turn(db, query="సాయంత్రం 5", history=hist, call_memory=mem)
                t3 = await _run_turn(db, query="రేపు", history=hist, call_memory=mem)
                _assert_voice_invariants([t1, t2, t3], caller_spoke_telugu=True)
                assert t1["stage_label"] == "BUYING_SIGNAL_READY"
                assert mem["call_state"]["plan_interest"] == "pro"
                assert mem["call_state"]["purchase_intent"] == "ready_to_buy"
                assert "advance" not in t1["reply"].lower()
                assert "Setup, payment details" in t1["reply"]
                assert t3["stage_label"] == "DEMO_STEP_ASK_NAME"

        # Scenario (c): Accepting demo ("ఆ చేయండి" / "చూస్తాం") skips re-offer straight to day/time
        async def run_scenario_c():
            for yes_phrase in ("ఆ చేయండి", "చూస్తాం"):
                mem = _new_call_memory()
                mem["stage"] = 6
                mem["demo_state"] = "offered"
                mem["demo_offered"] = True
                mem["call_state"]["demo_status"] = "offered"
                hist: List[Dict[str, str]] = []
                t1 = await _run_turn(db, query=yes_phrase, history=hist, call_memory=mem)
                t2 = await _run_turn(db, query="రేపు", history=hist, call_memory=mem)
                _assert_voice_invariants([t1, t2], caller_spoke_telugu=True)
                assert t1["stage_label"] == "DEMO_STEP_1_DAY"
                assert t2["stage_label"] == "DEMO_STEP_2_TIME"

        # Scenario (d): After booking + "Thank you" -> warm Telugu goodbye, no English fallback, no new offers
        async def run_scenario_d():
            mem = _new_call_memory()
            mem["stage"] = 7
            mem["demo_state"] = "booked"
            mem["call_state"].update({
                "demo_status": "booked",
                "demo_datetime": "రేపు సోమవారం సాయంత్రం 5",
                "plan_interest": "pro",
                "purchase_intent": "ready_to_buy",
                "name": "Lokesh",
                "phone_confirmed": True,
                "call_language": "Telugu",
            })
            mem["demo_booking"] = {"name": "Lokesh", "is_tomorrow": True, "spoken_day_date": "రేపు సోమవారం", "spoken_time_natural": "సాయంత్రం 5"}
            hist: List[Dict[str, str]] = []
            t1 = await _run_turn(db, query="Thank you", history=hist, call_memory=mem)
            _assert_voice_invariants([t1], caller_spoke_telugu=True)
            assert t1["stage_label"] == "DEMO_STEP_6_END"
            assert "Thank you Lokesh గారు, రేపు మాట్లాడదాం!" in t1["reply"]

        # Scenario (e): Question during booking answered FIRST without jumping straight to next step
        async def run_scenario_e():
            mem = _new_call_memory()
            mem["stage"] = 7
            mem["demo_state"] = "step_day"
            mem["call_state"]["demo_status"] = "accepted"
            hist: List[Dict[str, str]] = []
            t1 = await _run_turn(db, query="Demo కి ఏమైనా charge ఉందా?", history=hist, call_memory=mem)
            _assert_voice_invariants([t1], caller_spoke_telugu=True)
            assert "free" in t1["reply"].lower()
            assert "రోజు" in t1["reply"]

        asyncio.run(run_scenario_a())
        asyncio.run(run_scenario_b())
        asyncio.run(run_scenario_c())
        asyncio.run(run_scenario_d())
        asyncio.run(run_scenario_e())

        # Verify STT deduplication, locality keyterms, price speech prep, and fallback localization
        merged = stt_mod.merge_stt_fragments([
            "ఈ plan నాకు నచ్చింది",
            "ఈ plan నాకు, నచ్చింది.",
            "ఈ plan నాకు నచ్చింది",
        ])
        assert merged == "ఈ plan నాకు నచ్చింది"

        terms = stt_mod.collect_contextual_keyterms(None, limit=50)
        for loc in ("Kukatpally", "Madhapur", "Vijayawada", "Guntur"):
            assert loc in terms

        prepped = tts_mod.prepare_for_speech("Advance plan ₹2,999 మరియు మైషాప్‌జీ", language="Telugu", for_tts=False)
        assert "2,999" not in prepped and "₹" not in prepped
        assert "మరియు" not in prepped and "మైషాప్" not in prepped
        assert "MyShopzzy" in prepped and "two thousand nine hundred ninety-nine rupees" in prepped

        fb = orch_mod.build_gemini_unavailable_fallback(
            language="English",
            call_state={"call_language": "Telugu", "demo_status": "booked", "demo_datetime": "రేపు సోమవారం సాయంత్రం 5"},
        )
        assert "If you'd like" not in fb and "రేపు సోమవారం సాయంత్రం 5" in fb
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
