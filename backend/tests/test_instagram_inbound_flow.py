"""Automated 8-test verification suite for MyShopzzy Instagram inbound sales flow.

Default mode uses a deterministic mocked stream_gemini_chat so offline runs cost zero credits.
Set LIVE_LLM_TESTS=1 to run the same 8 scenarios against the real configured Gemini LLM.
"""

import asyncio
from datetime import datetime
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import pytest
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
from app.services import qdrant_service as qdrant_module  # noqa: E402
from app.services import voice_orchestrator as orch_mod  # noqa: E402

IS_LIVE_LLM = os.getenv("LIVE_LLM_TESTS") == "1"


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
                "KB_TOPIC: Store Features & Business Types\n"
                "Spoken Summary: Orders from your website come into one clean screen. "
                "Vegetables stores get weight variants like five hundred grams and one kg with price and stock. "
                "Jewellery stores get ten photos plus product videos per item and rings, chains, earrings categories. "
                "Courier delivery via Shiprocket and shop billing with GST, cash, card, UPI are supported."
            ),
            token_count=60,
        ),
        DocumentChunk(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=1,
            page_number=2,
            content=(
                "KB_TOPIC: Annual Subscription Plans\n"
                "Spoken Summary: Pro Plan is 1,999 rupees per year with unlimited products, POS shop billing, delivery charges, barcode scanner, Shiprocket, coupons, inventory tracking, own payment gateway, hot sales, and no commission. "
                "Advance Plan is 2,999 rupees per year with everything in Pro plus international orders and web push notifications, and no commission. "
                "Free Trial is 15 days with no card needed, up to 25 products, and 5% sales commission."
            ),
            token_count=65,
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
        "customer_phone": "9876543210",
        "used_reactions": [],
        "used_fillers": [],
        "used_questions": [],
        "used_sentences": [],
        "last_filler_turn": -3,
        "explain_parts_covered": [],
        "call_state": {
            "enquiry_confirmed": None,
            "free_now": None,
            "callback_time": None,
            "demo_status": "not_offered",
            "demo_datetime": None,
            "plan_interest": None,
            "purchase_intent": "none",
            "name": None,
            "phone_confirmed": False,
            "last_question_asked": None,
            "call_language": "Telugu",
            "phrases_used": [],
        },
    }


def _count_sentences(text: str) -> int:
    return len([s.strip() for s in re.split(r"(?<=[.!?।])\s+", (text or "").strip()) if s.strip()])


def _assert_all_fail_rules(
    turns: List[Dict[str, Any]],
    *,
    opening: str = "",
    caller_spoke_telugu: bool = True,
) -> None:
    """Enforce every automatic FAIL check (digits, 4-sent cap, claims, no plan-feature tie, no verbatim repeats)."""
    claims = orch_mod.load_sales_claims()
    saw_accepted_or_booked = False
    asked_questions: List[str] = []
    seen_sentences: set[str] = set()
    if opening:
        for s in re.split(r"(?<=[.!?।])\s+", opening.strip()):
            if s.strip():
                seen_sentences.add(re.sub(r"\s+", " ", s.strip().lower()))

    for idx, t in enumerate(turns):
        reply = t["reply"]
        st = t.get("call_state") or {}
        stage_lbl = str(t.get("stage_label") or "")

        assert not re.search(r"[0-9₹]", reply), f"FAIL [digits/₹ in spoken text] turn {idx}: {reply}"
        sc = _count_sentences(reply)
        assert sc <= 4, f"FAIL [>4 sentences ({sc})] turn {idx}: {reply}"
        assert "మరియు" not in reply, f"FAIL [మరియు] turn {idx}: {reply}"
        assert "గంటలకి కి" not in reply and "గంటలకు కు" not in reply, f"FAIL [duplicate కి] turn {idx}: {reply}"
        assert "మైషాప్" not in reply, f"FAIL [మైషాప్‌జీ] turn {idx}: {reply}"
        assert "\ufffd" not in reply and not re.search(r"[\u0C15-\u0C39]\s+[\u0C3E-\u0C4D]", reply), (
            f"FAIL [broken Telugu characters] turn {idx}: {reply}"
        )
        assert not re.search(r"[~^{}|\\<>@#]", reply), f"FAIL [stray symbol] turn {idx}: {reply}"
        assert not re.search(r"\b(?:classic\s+view|table\s+view|sku)\b", reply, re.I), (
            f"FAIL [software jargon] turn {idx}: {reply}"
        )
        for sent in re.split(r"(?<=[.!?।])\s+", reply):
            assert not (re.search(r"\b(?:sir|madam)\b", sent, re.I) and "అండి" in sent), (
                f"FAIL [mixed sir + అండి] turn {idx}: {sent}"
            )

        # Never repeat any sentence word-for-word in the same call
        for sent in re.split(r"(?<=[.!?।])\s+", reply.strip()):
            s_norm = re.sub(r"\s+", " ", sent.strip().lower())
            if s_norm:
                assert s_norm not in seen_sentences, f"FAIL [repeated sentence verbatim '{sent}'] turn {idx}: {reply}"
                seen_sentences.add(s_norm)

        if caller_spoke_telugu:
            assert t.get("language") != "English", f"FAIL [English reply in Telugu call] turn {idx}: {reply}"
            has_telugu = any(0x0C00 <= ord(c) <= 0x0C7F for c in reply)
            assert has_telugu or reply.lower().startswith(("hello", "thank you")), (
                f"FAIL [Pure English reply] turn {idx}: {reply}"
            )

        if not (claims.get("instant_website") or {}).get("confirmed", False):
            assert not re.search(r"కొన్ని\s*నిమిషాల్లో|ready\s+in\s+minutes", reply, re.I), (
                f"FAIL [unconfirmed instant_website] turn {idx}: {reply}"
            )
        if not (claims.get("no_commission") or {}).get("confirmed", False):
            assert not re.search(r"commission\s+తీసుకోము|commission\s+తీసుకోదు|no\s+commission|zero\s+commission", reply, re.I), (
                f"FAIL [unconfirmed no_commission] turn {idx}: {reply}"
            )
        if not (claims.get("free_trial") or {}).get("confirmed", False):
            assert not re.search(r"fifteen[-\s]*days?\s*free\s*trial|free\s*trial", reply, re.I), (
                f"FAIL [unconfirmed free_trial] turn {idx}: {reply}"
            )
        if not (claims.get("client_examples") or {}).get("confirmed", False):
            assert not re.search(r"websites?\s*చేశాం|twenty\s+to\s+thirty\s+businesses|fifty\+", reply, re.I), (
                f"FAIL [unconfirmed client_examples] turn {idx}: {reply}"
            )

        if not (claims.get("international_plan") or {}).get("confirmed", False):
            assert not re.search(r"nine\s+thousand\s+five\s+hundred|9,?599|international\s+plan", reply, re.I), (
                f"FAIL [unconfirmed international_plan] turn {idx}: {reply}"
            )

        # Never state any unlisted plan feature outside verified Pro/Advance catalog
        assert not re.search(
            r"(?:pro|advance|plan)[^.!?।]*(?:employee\s+permissions|shipmozo|\berp\b|\bcrm\b|whatsapp\s+bot|loyalty|tally|multi[-\s]?branch|ai\s+chatbot)",
            reply,
            re.I,
        ), f"FAIL [unlisted plan feature claimed] turn {idx}: {reply}"

        if saw_accepted_or_booked:
            assert stage_lbl != "DEMO_OFFER", f"FAIL [demo re-offered] turn {idx}: {reply}"
            assert not re.search(r"arrange\s*చేయమంటారా|demo\s*చూపిస్తా\s*sir.*మీకు\s*okay", reply, re.I), (
                f"FAIL [demo re-offered in text] turn {idx}: {reply}"
            )
        if st.get("demo_status") in {"accepted", "booked"}:
            saw_accepted_or_booked = True

        assert not orch_mod.find_unexplained_jargon_terms(reply), (
            f"FAIL [unexplained jargon] turn {idx}: {orch_mod.find_unexplained_jargon_terms(reply)} in {reply}"
        )
        assert not orch_mod.find_incomplete_agent_questions(reply), (
            f"FAIL [incomplete/verbless question] turn {idx}: {orch_mod.find_incomplete_agent_questions(reply)} in {reply}"
        )

        if t.get("stage_label") not in {"DEMO_STEP_1_DAY", "DEMO_STEP_2_TIME", "DEMO_STEP_ASK_NAME"} or "?" not in t.get("user", ""):
            for s in re.split(r"(?<=[.!?।])\s+", reply):
                s_clean = s.strip()
                if s_clean.endswith("?") and len(s_clean.split()) >= 4:
                    q_norm = re.sub(r"\s+", " ", s_clean.lower())
                    assert q_norm not in asked_questions, f"FAIL [duplicate question '{s_clean}'] turn {idx}: {reply}"
                    asked_questions.append(q_norm)


async def _run_turn(
    db: Session,
    *,
    query: str,
    history: List[Dict[str, str]],
    call_memory: Dict[str, Any],
) -> Dict[str, Any]:
    import time as _t

    t0 = _t.perf_counter()
    events = []
    async for ev in orch_mod.stream_assistant_response(
        db,
        query=query,
        history=history,
        channel="web",
        language_override="Telugu",
        fallback_language="Telugu",
        call_memory=call_memory,
    ):
        events.append(ev)
    latency_ms = round((_t.perf_counter() - t0) * 1000.0, 1)
    delta_text = "".join(e.get("text") or "" for e in events if e.get("event") == "delta").strip()
    complete_ev = [e for e in events if e.get("event") == "complete"][-1]
    reply = complete_ev["text"]
    assert delta_text == reply, f"delta/complete mismatch: delta={delta_text!r} complete={reply!r}"
    history.append({"role": "customer", "content": query})
    history.append({"role": "assistant", "content": reply})
    return {
        "user": query,
        "reply": reply,
        "delta_text": delta_text,
        "latency_ms": latency_ms,
        "language": complete_ev.get("language"),
        "stage_label": complete_ev.get("stage_label"),
        "customer_profile": dict(complete_ev.get("customer_profile") or {}),
        "call_state": dict(complete_ev.get("call_state") or call_memory.get("call_state") or {}),
        "call_ended": bool(complete_ev.get("call_ended")),
    }


def _install_mock_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_stream_gemini(**kwargs):
        sys_p = kwargs.get("system_prompt") or ""
        q = (kwargs.get("query") or "").lower()
        if "GOAL (STEP 3)" in sys_p:
            yield "థాంక్యూ sir. మీరు ఏ business చేస్తున్నారు sir?"
            return
        if "GOAL (STEP 4):" in sys_p:
            if "clothing" in sys_p.lower():
                yield "ఓ, clothing shop ఆ sir! మీకు ఇప్పటికే ఏమైనా website ఉందా sir?"
            else:
                yield "ఓ, vegetables ఆ sir! మీకు ఇప్పటికే ఏమైనా website ఉందా sir?"
            return
        if "GOAL (STEP 4 - ORDERS CHANNEL)" in sys_p:
            yield "మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు sir, Instagram లోనా, WhatsApp లోనా?"
            return
        if "GOAL (STEP 5/6)" in sys_p:
            if "Jewellery Store" in sys_p and "Kukatpally" in sys_p:
                yield "ఓ, Kukatpally లో jewellery shop ఆ sir, super! MyShopzzy లో మీ jewellery store కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది, customers pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది, మేము commission తీసుకోము."
                return
            yield "అలాగా sir! MyShopzzy లో మీ shop కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది. Customers pay చేసిన డబ్బు నేరుగా మీ account కే వస్తుంది, మేము commission తీసుకోము."
            return
        if "features" in q or "ఫీచర్స్" in q:
            if "Jewellery" in sys_p:
                yield "మీ jewellery అన్నీ ఒక్కో product కి ten photos ఇంకా videos తో website లో పెట్టొచ్చు sir. Customer online లో pay చేస్తే డబ్బు నేరుగా మీ account కి వస్తుంది."
            else:
                yield "మీ vegetables అన్నీ photo, price తో website లో పెట్టొచ్చు sir, five hundred grams ఇంకా one kg అని వేరు వేరు price పెట్టొచ్చు. Orders అన్నీ WhatsApp లో వెతకక్కర్లేదు, అన్నీ ఒకే screen లో కనిపిస్తాయి."
            return
        if "GOAL (STEP 6" in sys_p:
            yield "Orders అన్నీ ఒకే screen లో కనిపిస్తాయి sir, customer direct గా website లో order చేస్తారు."
            return
        yield "సరే sir, మా MyShopzzy లో మీ business కి online selling చాలా easy అవుతుంది."

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", fake_stream_gemini)


@pytest.fixture
def scenario_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant_ig"))
    monkeypatch.setattr(
        orch_mod,
        "_get_ist_now",
        lambda now_ist=None: now_ist or datetime(2026, 12, 14, 15, 0, tzinfo=ZoneInfo("Asia/Kolkata")),
    )
    if IS_LIVE_LLM:
        from dotenv import dotenv_values

        env_vals = dotenv_values(BACKEND_DIR / ".env") if (BACKEND_DIR / ".env").is_file() else {}
        live_key = (env_vals.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY") or orch_mod.settings.GEMINI_API_KEY or "").strip()
        live_model = (os.getenv("LIVE_LLM_MODEL") or env_vals.get("GEMINI_MODEL") or os.getenv("GEMINI_MODEL") or orch_mod.settings.GEMINI_MODEL or "gemini-2.5-flash").strip()
        assert live_key, "LIVE_LLM_TESTS=1 requires GEMINI_API_KEY in backend/.env or environment"
        monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", live_key)
        monkeypatch.setattr(orch_mod.settings, "GEMINI_MODEL", live_model)
    else:
        monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "test-key")
        monkeypatch.setattr(orch_mod.settings, "GEMINI_MODEL", "gemini-3.5-flash-lite")
        _install_mock_gemini(monkeypatch)
    db, engine = _make_seeded_session()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()
        qdrant_module.reset_qdrant_client_cache()


def _print_transcript(title: str, opening: str, turns: List[Dict[str, Any]]) -> None:
    print(f"\n=== {title} (LIVE_LLM={int(IS_LIVE_LLM)}) ===")
    if opening:
        print(f"Agent [OPEN]: {opening}")
    for i, t in enumerate(turns, 1):
        print(f"Customer ({i}): {t['user']}")
        print(f"Agent [{t.get('stage_label')}]: {t['reply']}")


def test_1_normal_flow(scenario_env):
    async def _run():
        mem = _new_call_memory()
        opening = orch_mod.build_initial_greeting(language="Telugu")
        assert "Instagram reel" in opening
        orch_mod.record_call_phrases(opening, mem)
        hist = [{"role": "assistant", "content": opening}]
        turns: List[Dict[str, Any]] = []
        for msg in [
            "హా అవును చేశాను",
            "హా free గానే ఉన్నా, చెప్పండి",
            "మాది vegetables business sir",
            "website లేదు, WhatsApp లో orders తీసుకుంటాను",
            "features ఏంటి?",
        ]:
            turns.append(await _run_turn(scenario_env, query=msg, history=hist, call_memory=mem))
        mem["demo_state"] = "offered"
        mem["demo_offered"] = True
        mem["call_state"]["demo_status"] = "offered"
        offer_line = orch_mod._get_demo_booking_step_prompt("offered", hon="sir", booking={}, call_memory=mem, language="Telugu")
        orch_mod.record_call_phrases(offer_line, mem)
        hist.append({"role": "assistant", "content": offer_line})
        # Use "ఈరోజు 5కి" with NO space to test Issue 4 time parsing directly
        for msg in ["సరే demo arrange చేయండి", "ఈరోజు 5కి", "Lokesh", "thank you"]:
            turns.append(await _run_turn(scenario_env, query=msg, history=hist, call_memory=mem))
        _print_transcript("TEST 1: Normal Flow", opening, turns)
        _assert_all_fail_rules(turns, opening=opening + " " + offer_line)
        assert turns[0]["stage_label"] == "STAGE_2_PERMISSION"
        assert mem["customer_profile"]["business_type"] == "Vegetables Shop"
        assert "website ఉందా" in turns[2]["reply"]
        # After "website లేదు", reply MUST include BOTH instant website AND direct account payment with no commission
        assert "కొన్ని నిమిషాల్లోనే ready అవుతుంది" in turns[3]["reply"]
        assert "నేరుగా" in turns[3]["reply"] and "bank account" in turns[3]["reply"] and "మేము commission తీసుకోము" in turns[3]["reply"]
        assert ("half kg" in turns[4]["reply"] or "five hundred grams" in turns[4]["reply"]) and "screen" in turns[4]["reply"]
        assert turns[5]["stage_label"] == "DEMO_STEP_1_DAY"
        # "ఈరోజు 5కి" confirmed directly without asking "ఎన్ని గంటలకు?"
        assert turns[6]["stage_label"] == "DEMO_STEP_ASK_NAME" and "సాయంత్రం ఐదు గంటలకి" in turns[6]["reply"]
        assert turns[7]["stage_label"] == "DEMO_STEP_5_REPEAT_BOOKING" and "Lokesh గారు" in turns[7]["reply"] and "సాయంత్రం ఐదు గంటలకి" in turns[7]["reply"]
        assert turns[8]["stage_label"] == "DEMO_STEP_6_END" and turns[8]["call_ended"] is True
        assert turns[8]["reply"] == "Thank you Lokesh గారు, సాయంత్రం మాట్లాడదాం!"

    asyncio.run(_run())


def test_2_several_answers_in_one_sentence(scenario_env):
    async def _run():
        mem = _new_call_memory()
        opening = orch_mod.build_initial_greeting(language="Telugu")
        orch_mod.record_call_phrases(opening, mem)
        hist = [{"role": "assistant", "content": opening}]
        turns = [
            await _run_turn(scenario_env, query="హా చేశాను", history=hist, call_memory=mem),
            await _run_turn(scenario_env, query="చెప్పండి sir", history=hist, call_memory=mem),
            await _run_turn(scenario_env, query="మాది Kukatpally లో jewellery shop sir, Instagram లో sell చేస్తాం, website లేదు.", history=hist, call_memory=mem),
        ]
        _print_transcript("TEST 2: Multi-Fact Single Sentence", opening, turns)
        _assert_all_fail_rules(turns, opening=opening)
        prof = mem["customer_profile"]
        assert prof["business_type"] == "Jewellery Store"
        assert prof["location"] == "Kukatpally"
        assert "Instagram" in prof["sales_channels"]
        assert prof["has_website"] == "no"
        r_low = turns[2]["reply"].lower()
        assert "website ఉందా" not in r_low and "ఏ business" not in r_low and "instagram లోనా" not in r_low
        assert "కొన్ని నిమిషాల్లోనే ready అవుతుంది" in turns[2]["reply"]
        assert "నేరుగా" in turns[2]["reply"] and "మేము commission తీసుకోము" in turns[2]["reply"]

    asyncio.run(_run())


def test_3_question_during_booking(scenario_env):
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 7
        mem["demo_state"] = "step_day"
        mem["demo_offered"] = True
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Vegetables Shop"
        prof["sales_channels"] = ["WhatsApp"]
        mem["call_state"]["demo_status"] = "accepted"
        opening = "మీరు ఏ time కి free గా ఉంటారు sir? అప్పుడు నేనే call చేసి demo చూపిస్తా."
        orch_mod.record_call_phrases(opening, mem)
        hist = [{"role": "assistant", "content": opening}]
        t_feat = await _run_turn(scenario_env, query="features ఏంటి?", history=hist, call_memory=mem)
        # Also test STT "5K okay sir" right after -> must confirm time directly without asking "ఎన్ని గంటలకు?"
        t_time = await _run_turn(scenario_env, query="ఈరోజు 5K okay sir", history=hist, call_memory=mem)
        turns = [t_feat, t_time]
        _print_transcript("TEST 3: Question During Booking + 5K Time Parse", opening, turns)
        _assert_all_fail_rules(turns, opening=opening)
        assert "five hundred grams" in t_feat["reply"] or "screen" in t_feat["reply"]
        assert "time" in t_feat["reply"].lower() and "free గా ఉంటారు" in t_feat["reply"]
        assert t_time["stage_label"] == "DEMO_STEP_ASK_NAME" and "సాయంత్రం ఐదు గంటలకి" in t_time["reply"]

    asyncio.run(_run())


def test_4_okay_plus_question_after_demo_offer(scenario_env):
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 6
        mem["demo_state"] = "offered"
        mem["demo_offered"] = True
        mem["call_state"]["demo_status"] = "offered"
        opening = "మీకు okay అయితే ఒకసారి demo చూపిస్తా sir. Arrange చేయమంటారా?"
        orch_mod.record_call_phrases(opening, mem)
        hist = [{"role": "assistant", "content": opening}]
        turns = [await _run_turn(scenario_env, query="Okay, price ఎంత?", history=hist, call_memory=mem)]
        _print_transcript("TEST 4: Okay + Question After Demo Offer (Pro + Advance Price)", opening, turns)
        _assert_all_fail_rules(turns, opening=opening)
        assert mem["call_state"]["demo_status"] not in {"accepted", "booked"}
        r_low = turns[0]["reply"].lower()
        assert "one thousand nine hundred ninety-nine" in r_low
        assert "two thousand nine hundred ninety-nine" in r_low
        assert "nine thousand five hundred" not in r_low

    asyncio.run(_run())


def test_5_buying_signal(scenario_env):
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 6
        mem["demo_state"] = "offered"
        mem["call_state"]["demo_status"] = "offered"
        opening = "Pro plan సంవత్సరానికి one thousand nine hundred ninety-nine rupees, Advance plan two thousand nine hundred ninety-nine rupees sir."
        orch_mod.record_call_phrases(opening, mem)
        hist = [{"role": "assistant", "content": opening}]
        turns = [await _run_turn(scenario_env, query="Pro plan నచ్చింది, start చేద్దాం", history=hist, call_memory=mem)]
        _print_transcript("TEST 5: Buying Signal", opening, turns)
        _assert_all_fail_rules(turns, opening=opening)
        assert mem["call_state"]["plan_interest"] == "pro"
        assert mem["call_state"]["purchase_intent"] == "ready_to_buy"
        assert "one thousand nine hundred" not in turns[0]["reply"].lower()
        assert "advance" not in turns[0]["reply"].lower() and "international" not in turns[0]["reply"].lower()
        assert "call చేసి" in turns[0]["reply"] and "time" in turns[0]["reply"].lower()

    asyncio.run(_run())


def test_6_busy_customer(scenario_env):
    async def _run():
        mem = _new_call_memory()
        opening = orch_mod.build_initial_greeting(language="Telugu")
        orch_mod.record_call_phrases(opening, mem)
        hist = [{"role": "assistant", "content": opening}]
        turns = [
            await _run_turn(scenario_env, query="ఇప్పుడు busy", history=hist, call_memory=mem),
            await _run_turn(scenario_env, query="సాయంత్రం ఆరు గంటలకు", history=hist, call_memory=mem),
        ]
        _print_transcript("TEST 6: Busy Customer", opening, turns)
        _assert_all_fail_rules(turns, opening=opening)
        assert mem["customer_profile"]["free_now"] is False
        assert turns[0]["stage_label"] == "STAGE_2_BUSY_ASK_TIME"
        assert "dashboard" not in turns[0]["reply"].lower() and "plan" not in turns[0]["reply"].lower()
        assert turns[1]["stage_label"] == "STAGE_2_CALLBACK_CONFIRMED" and turns[1]["call_ended"] is True

    asyncio.run(_run())


def test_7_does_not_remember_enquiry(scenario_env):
    async def _run():
        mem = _new_call_memory()
        opening = orch_mod.build_initial_greeting(language="Telugu")
        orch_mod.record_call_phrases(opening, mem)
        hist = [{"role": "assistant", "content": opening}]
        turns = [
            await _run_turn(scenario_env, query="గుర్తులేదు sir, నేను చేయలేదు అనుకుంటా", history=hist, call_memory=mem),
            await _run_turn(scenario_env, query="హా పర్లేదు చెప్పండి", history=hist, call_memory=mem),
        ]
        _print_transcript("TEST 7: Doesn't Remember Enquiry", opening, turns)
        _assert_all_fail_rules(turns, opening=opening)
        assert mem["customer_profile"]["enquiry_confirmed"] is False
        assert "online store" in turns[0]["reply"] and "two minutes" in turns[0]["reply"]
        assert turns[1]["stage_label"] == "STAGE_3_BUSINESS"

    asyncio.run(_run())


def test_8_after_booking_thank_you(scenario_env):
    async def _run():
        cases = [
            ({"name": "Lokesh", "is_today": True, "is_tomorrow": False, "spoken_day_date": "ఈరోజు సోమవారం", "spoken_time_natural": "సాయంత్రం ఐదు గంటలకి"}, "సాయంత్రం మాట్లాడదాం!"),
            ({"name": "Lokesh", "is_today": False, "is_tomorrow": True, "spoken_day_date": "రేపు మంగళవారం", "spoken_time_natural": "సాయంత్రం ఐదు గంటలకి"}, "రేపు మాట్లాడదాం!"),
            ({"name": "Lokesh", "is_today": False, "is_tomorrow": False, "weekday": "Wednesday", "weekday_te": "బుధవారం", "spoken_day_date": "బుధవారం, 16 December", "spoken_time_natural": "సాయంత్రం ఐదు గంటలకి"}, "బుధవారం మాట్లాడదాం!"),
        ]
        for booking_obj, expected_bye in cases:
            mem = _new_call_memory()
            mem["stage"] = 7
            mem["demo_state"] = "booked"
            mem["call_state"].update({
                "demo_status": "booked",
                "demo_datetime": f"{booking_obj['spoken_day_date']} {booking_obj['spoken_time_natural']}",
                "name": "Lokesh",
                "phone_confirmed": True,
                "call_language": "Telugu",
            })
            mem["demo_booking"] = dict(booking_obj)
            open_line = f"సరే Lokesh గారు, {booking_obj['spoken_day_date']} {booking_obj['spoken_time_natural']} నేనే call చేసి demo చూపిస్తా."
            orch_mod.record_call_phrases(open_line, mem)
            hist = [{"role": "assistant", "content": open_line}]
            t = await _run_turn(scenario_env, query="thank you", history=hist, call_memory=mem)
            _assert_all_fail_rules([t], opening=open_line)
            assert t["stage_label"] == "DEMO_STEP_6_END" and t["call_ended"] is True
            assert f"Thank you Lokesh గారు, {expected_bye}" == t["reply"]
        _print_transcript("TEST 8: After Booking + Thank You", open_line, [t])

    asyncio.run(_run())


def test_9_plan_difference_trial_and_unlisted_features(scenario_env):
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 6
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Vegetables Shop"
        prof["has_website"] = "no"
        prof["sales_channels"] = ["WhatsApp"]
        hist: List[Dict[str, str]] = []

        t_diff = await _run_turn(scenario_env, query="difference ఏంటి?", history=hist, call_memory=mem)
        t_unlisted = await _run_turn(scenario_env, query="Pro లో employee permissions ఉందా?", history=hist, call_memory=mem)
        t_trial = await _run_turn(scenario_env, query="free trial ఉందా?", history=hist, call_memory=mem)
        turns = [t_diff, t_unlisted, t_trial]
        _print_transcript("TEST 9: Plan Difference, Unlisted Features & Free Trial", "", turns)
        _assert_all_fail_rules(turns, caller_spoke_telugu=True)

        # Exact verified Pro vs Advance comparison: ONLY international orders + web push/offer notifications as Advance-only
        d_txt = t_diff["reply"]
        assert "వేరే దేశాల నుంచి orders" in d_txt
        assert "offer notifications" in d_txt or "push notifications" in d_txt
        assert "Pro సరిపోతుంది" in d_txt
        assert not re.search(r"Advance లో extra[^.!?।]*(?:POS|billing|Shiprocket|coupons|barcode|employee)", d_txt, re.I)

        # Unlisted plan feature must NOT be invented
        assert "Demo లో exact గా చూపిస్తా" in t_unlisted["reply"]

        # Free trial must mention 5% commission, paid plans no commission
        tr_low = t_trial["reply"].lower()
        assert "fifteen" in tr_low and "five percent" in tr_low

    asyncio.run(_run())


def test_10_oclock_stray_digit_and_ambiguous_time(scenario_env):
    async def _run():
        # A: "Tomorrow 5 o'clock-కి చేయండి sir" -> confirms tomorrow 5 PM with zero time follow-up
        mem_a = _new_call_memory()
        mem_a["stage"] = 7
        mem_a["demo_state"] = "step_day"
        mem_a["demo_offered"] = True
        mem_a["call_state"]["demo_status"] = "accepted"
        hist_a: List[Dict[str, str]] = []
        t_a = await _run_turn(scenario_env, query="Tomorrow 5 o'clock-కి చేయండి sir", history=hist_a, call_memory=mem_a)
        _assert_all_fail_rules([t_a])
        assert mem_a["demo_booking"].get("time_24h") == "17:00"
        assert mem_a["demo_booking"].get("is_tomorrow") is True
        assert t_a["stage_label"] == "DEMO_STEP_ASK_NAME"
        assert "రేపు మంగళవారం" in t_a["reply"] and "ఐదు గంటలకి" in t_a["reply"]

        # B: "8. Tomorrow 5 o'clock" -> ignores leading "8." and confirms tomorrow 5 PM
        mem_b = _new_call_memory()
        mem_b["stage"] = 7
        mem_b["demo_state"] = "step_day"
        mem_b["demo_offered"] = True
        mem_b["call_state"]["demo_status"] = "accepted"
        t_b = await _run_turn(scenario_env, query="8. Tomorrow 5 o'clock", history=[], call_memory=mem_b)
        _assert_all_fail_rules([t_b])
        assert mem_b["demo_booking"].get("time_24h") == "17:00"
        assert t_b["stage_label"] == "DEMO_STEP_ASK_NAME"

        # C: "5. 7 o'clock" -> must ask clarification ("5 ఆ, 7 ఆ?"), never silently pick one
        mem_c = _new_call_memory()
        mem_c["stage"] = 7
        mem_c["demo_state"] = "step_time"
        mem_c["demo_offered"] = True
        mem_c["call_state"]["demo_status"] = "accepted"
        mem_c["demo_booking"] = {"date": orch_mod._get_ist_now().date(), "spoken_day_date": "రేపు మంగళవారం", "is_tomorrow": True}
        hist_c: List[Dict[str, str]] = []
        t_c1 = await _run_turn(scenario_env, query="5. 7 o'clock", history=hist_c, call_memory=mem_c)
        t_c2 = await _run_turn(scenario_env, query="5", history=hist_c, call_memory=mem_c)
        _print_transcript("TEST 10: o'clock, Stray Digit & Two-Time Clarification", "", [t_a, t_b, t_c1, t_c2])
        _assert_all_fail_rules([t_c1, t_c2])
        assert t_c1["stage_label"] == "DEMO_STEP_3_AMBIGUOUS_TIME"
        assert ("5 ఆ, 7 ఆ" in t_c1["reply"]) or ("five ఆ, seven ఆ" in t_c1["reply"])
        assert mem_c["demo_booking"].get("time_24h") == "17:00"
        assert t_c2["stage_label"] == "DEMO_STEP_ASK_NAME"

    asyncio.run(_run())


def test_11_broken_telugu_sanitization_before_tts(scenario_env, monkeypatch: pytest.MonkeyPatch):
    async def _run():
        async def broken_llm(**kwargs):
            yield "రేపు సాయంత్రం వార ో లో demo ## ~ \ufffd చూపిస్తా sir."

        monkeypatch.setattr(orch_mod, "stream_gemini_chat", broken_llm)
        mem = _new_call_memory()
        mem["stage"] = 6
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Vegetables Shop"
        prof["has_website"] = "no"
        prof["sales_channels"] = ["WhatsApp"]
        prof["main_problem"] = "manage orders"

        t = await _run_turn(scenario_env, query="చెప్పండి sir", history=[], call_memory=mem)
        _print_transcript("TEST 11: Broken Telugu Repair Before TTS", "", [t])
        _assert_all_fail_rules([t])
        assert "వారో" in t["reply"]
        assert "వార ో" not in t["reply"]
        assert "##" not in t["reply"] and "~" not in t["reply"] and "\ufffd" not in t["reply"]

    asyncio.run(_run())


def test_12_choppy_speech_fixes_and_part_c_small_bugs(scenario_env):
    from app.services import sarvam_tts_service as tts_mod

    # Part A: extract_ready_tts_segment NEVER splits on commas or mid-sentence 2-4 words
    buf = "అలాగా sir, MyShopzzy లో మీ clothing shop కి website ready అవుతుంది"
    seg, rem = tts_mod.extract_ready_tts_segment(buf, flush=False, is_first_segment=True)
    assert seg == "" and rem == buf
    full_line = buf + ". మీరు ఇంకా details కావాలా?"
    seg1, rem1 = tts_mod.extract_ready_tts_segment(full_line, flush=False, is_first_segment=True)
    assert seg1 == buf + "."
    assert rem1 == "మీరు ఇంకా details కావాలా?"

    # Part A4: prepare_for_speech keeps LLM clause commas but removes commas around short English words & avoids adding new commas
    norm = tts_mod.prepare_for_speech(
        "Hello sir, మీరు Instagram, లో sell చేస్తున్నారా — చాలా బాగుంది, కానీ website లేదు.",
        language="Telugu",
        for_tts=True,
    )
    assert "Instagram లో" in norm
    assert "sir మీరు" in norm
    assert "బాగుంది, కానీ" in norm

    async def _run():
        # Part C Bug 1 + Bug 2: Wrong business slot ("website ఏం లేదు") + physical shop billing mention
        mem1 = _new_call_memory()
        mem1["stage"] = 4
        prof1 = orch_mod.get_or_init_customer_profile(mem1)
        prof1["business_type"] = "Clothing & Apparel"
        prof1["has_physical_shop"] = True
        prof1["sales_channels"] = ["shop"]
        t_pitch = await _run_turn(scenario_env, query="మాకు website ఏం లేదు", history=[], call_memory=mem1)
        assert "website ఏం లేదు కి" not in t_pitch["reply"]
        assert "మీ clothing shop కి" in t_pitch["reply"]
        assert "మీ shop కి offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు" in t_pitch["reply"]

        # Part C Bug 1 fallback when business unknown -> "మీ shop కి"
        prof_unk = orch_mod._quick_extract_profile_updates("మాకు website ఏం లేదు", {}, awaiting_website=True)
        assert "business_type" not in prof_unk
        assert orch_mod._format_business_slot(None) == "shop"

        # Part C Bug 3: purchase_intent = ready_to_buy uses setup/payment confirmation, NEVER "demo చూపిస్తా"
        mem3 = _new_call_memory()
        mem3["stage"] = 6
        mem3["demo_state"] = "offered"
        mem3["call_state"]["demo_status"] = "offered"
        hist3: List[Dict[str, str]] = []
        await _run_turn(scenario_env, query="Pro plan నచ్చింది, start చేద్దాం", history=hist3, call_memory=mem3)
        await _run_turn(scenario_env, query="రేపు సాయంత్రం ఐదు గంటలకి", history=hist3, call_memory=mem3)
        t_conf = await _run_turn(scenario_env, query="Lokesh", history=hist3, call_memory=mem3)
        _print_transcript("TEST 12: Ready-to-Buy Confirmation", "", [t_pitch, t_conf])
        assert mem3["call_state"]["purchase_intent"] == "ready_to_buy"
        assert "setup, payment కోసం నేనే call చేసి help చేస్తా" in t_conf["reply"]
        assert "demo చూపిస్తా" not in t_conf["reply"]

    asyncio.run(_run())


def test_13_live_line1_mixed_refusal_and_reopen(scenario_env):
    async def _run():
        mem = _new_call_memory()
        opening = orch_mod.build_initial_greeting(language="Telugu")
        hist = [{"role": "assistant", "content": opening}, {"role": "customer", "content": "హా చెప్పండి"}, {"role": "assistant", "content": "ఒక two minutes మాట్లాడొచ్చా sir?"}]
        mem["stage"] = 2
        t1 = await _run_turn(scenario_env, query="ఆ free-యే వద్దు sir, చెప్పండి.", history=hist, call_memory=mem)
        _print_transcript("TEST 13: Live Line 1 Mixed Signal + Reopen", "", [t1])
        _assert_all_fail_rules([t1])
        assert t1["call_ended"] is False
        assert "have a nice day" not in t1["reply"].lower()

        # Reopen after ended call: keep same step instead of staying closed or skipping
        mem_re = _new_call_memory()
        mem_re["stage"] = 6
        mem_re["prev_stage_before_end"] = 2
        mem_re["call_ended"] = True
        t_re = await _run_turn(scenario_env, query="చెప్పండి sir, నా shop గురించి మాట్లాడొచ్చు", history=[], call_memory=mem_re)
        assert mem_re["call_ended"] is False
        assert t_re["call_ended"] is False

    asyncio.run(_run())


def test_14_live_line2_hello_line_check(scenario_env):
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 2
        last_q = "ఇప్పుడు ఒక two minutes మాట్లాడొచ్చా sir, free గా ఉన్నారా?"
        mem["call_state"]["last_question_asked"] = last_q
        hist = [{"role": "assistant", "content": last_q}]
        t = await _run_turn(scenario_env, query="Hello.", history=hist, call_memory=mem)
        _print_transcript("TEST 14: Live Line 2 Hello Line Check", last_q, [t])
        _assert_all_fail_rules([t], opening=last_q)
        assert mem["stage"] == 2
        assert t["stage_label"] == "LINE_CHECK_REPEAT_QUESTION"
        assert "వినపడుతుంది" in t["reply"]
        assert t["reply"].lower() != last_q.lower()

    asyncio.run(_run())


def test_15_live_line3_annoyed_what_did_i_say(scenario_env):
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 4
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Clothing & Apparel"
        mem["call_state"]["last_question_asked"] = "మీకు ఇప్పటికే ఏమైనా website ఉందా sir?"
        hist = [
            {"role": "assistant", "content": "ఇంతకీ మీది ఏ business sir?"},
            {"role": "customer", "content": "మాది clothes business అండి."},
            {"role": "assistant", "content": "మీకు ఇప్పటికే ఏమైనా website ఉందా sir?"},
        ]
        t = await _run_turn(scenario_env, query="Hello, నేను ఏం చెప్పాను? నువ్వేం మాట్లాడుతున్నావ్?", history=hist, call_memory=mem)
        _print_transcript("TEST 15: Live Line 3 Annoyed Customer", "", [t])
        _assert_all_fail_rules([t])
        assert not t["reply"].startswith("చెప్తా sir")
        assert "నేను గా" not in t["reply"]
        assert "Sorry" in t["reply"] and "miss అయ్యాను" in t["reply"]
        assert "clothing" in t["reply"].lower() or "website" in t["reply"].lower()

    asyncio.run(_run())


def test_16_live_line4_clothes_no_instagram_invention(scenario_env):
    async def _run():
        mem = _new_call_memory()
        opening = orch_mod.build_initial_greeting(language="Telugu")
        orch_mod.record_call_phrases(opening, mem)
        mem["stage"] = 2
        hist = [
            {"role": "assistant", "content": opening},
            {"role": "customer", "content": "హా చెప్పండి"},
            {"role": "assistant", "content": "ఒక two minutes మాట్లాడొచ్చా sir, free గా ఉన్నారా?"},
        ]
        t = await _run_turn(scenario_env, query="మాది. Clothes business అండి.", history=hist, call_memory=mem)
        _print_transcript("TEST 16: Live Line 4 Clothes Business (No Invented Instagram / No Demo)", opening, [t])
        _assert_all_fail_rules([t])
        assert mem["customer_profile"]["business_type"] == "Clothing & Apparel"
        assert "Instagram" not in (mem["customer_profile"].get("sales_channels") or [])
        assert "instagram" not in t["reply"].lower() and "whatsapp" not in t["reply"].lower()
        assert "demo చూపిస్తా" not in t["reply"].lower() and "arrange చేయమంటారా" not in t["reply"].lower()
        assert "website" in t["reply"].lower() and "?" in t["reply"]
        assert mem["call_state"]["demo_status"] == "not_offered"

    asyncio.run(_run())


def test_17_live_line5_multipart_tomorrow_5_pro_plan(scenario_env):
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 6
        mem["demo_state"] = "idle"
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Clothing & Apparel"
        prof["has_website"] = "no"
        t = await _run_turn(scenario_env, query="రేపు. 5 o'clock. Pro Plan okay sir.", history=[], call_memory=mem)
        _print_transcript("TEST 17: Live Line 5 Multi-Part Booking", "", [t])
        _assert_all_fail_rules([t])
        assert mem["call_state"]["plan_interest"] == "pro"
        assert mem["call_state"]["purchase_intent"] == "ready_to_buy"
        assert mem["demo_booking"].get("time_24h") == "17:00"
        assert mem["demo_booking"].get("is_tomorrow") is True
        assert "Pro plan" in t["reply"] and "రేపు" in t["reply"] and "సాయంత్రం ఐదు గంటలకి" in t["reply"]
        assert "setup" in t["reply"].lower()
        assert "one thousand nine hundred" not in t["reply"].lower()
        assert "ఏ time" not in t["reply"].lower() and "ఎన్ని గంటలకు" not in t["reply"].lower()

    asyncio.run(_run())


def test_18_live_line6_negated_tomorrow_annoyed_5_oclock(scenario_env):
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 7
        mem["demo_state"] = "step_day"
        mem["demo_offered"] = True
        mem["call_state"]["demo_status"] = "accepted"
        prev_q = "ఇంతకీ ఏ time కి free గా ఉంటారు sir?"
        mem["call_state"]["last_question_asked"] = prev_q
        mem["used_questions"] = [prev_q]
        hist = [
            {"role": "assistant", "content": prev_q},
            {"role": "customer", "content": "సాయంత్రం 5 o'clock కి free గా ఉంటాను"},
            {"role": "assistant", "content": prev_q},
        ]
        t = await _run_turn(
            scenario_env,
            query="నేను రేపు లేను. 5 o'clock free-గా ఉంటానని చెప్పాను కదా?",
            history=hist,
            call_memory=mem,
        )
        _print_transcript("TEST 18: Live Line 6 Negated Tomorrow + Annoyed Time Recovery", prev_q, [t])
        _assert_all_fail_rules([t])
        assert not mem["demo_booking"].get("is_tomorrow")
        assert mem["demo_booking"].get("time_24h") == "17:00"
        assert "సాయంత్రం ఐదు గంటలకి" in t["reply"]
        assert prev_q.lower() not in t["reply"].lower()
        assert "Sorry" in t["reply"] and "miss అయ్యాను" in t["reply"]

    asyncio.run(_run())


def test_19_part_b_all_four_fixes(scenario_env):
    from app.services import sarvam_stt_service as stt_mod

    # B4: STT duplicate clauses within a single transcript string must be deduplicated cleanly
    raw_dup = "లేదు sir, website ఏమీ. website ఏం లేదు sir, present అయితే. లేదు sir, website ఏమీ."
    cleaned_dup = stt_mod.deduplicate_stt_transcript(raw_dup)
    assert cleaned_dup.count("లేదు sir, website ఏమీ") == 1
    assert "present అయితే" in cleaned_dup

    async def _run():
        # B1: Single unfinished word ("మాది.") waits gently without re-asking full business question
        mem1 = _new_call_memory()
        mem1["stage"] = 3
        t_inc = await _run_turn(scenario_env, query="మాది.", history=[], call_memory=mem1)
        assert t_inc["stage_label"] == "INCOMPLETE_SPEECH_WAIT"
        assert mem1["stage"] == 3
        assert "ఏ business" not in t_inc["reply"]

        # B2: Consistent no-website pitch even from clean stage 4 or stage 6 reply
        mem2 = _new_call_memory()
        mem2["stage"] = 4
        orch_mod.get_or_init_customer_profile(mem2)["business_type"] = "Clothing & Apparel"
        t_nw = await _run_turn(scenario_env, query=raw_dup, history=[], call_memory=mem2)
        assert "website కొన్ని నిమిషాల్లోనే ready" in t_nw["reply"]
        assert "మీ customers website లో కొని pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది sir, మేము commission తీసుకోము." in t_nw["reply"]

        mem2b = _new_call_memory()
        mem2b["stage"] = 6
        orch_mod.get_or_init_customer_profile(mem2b)["business_type"] = "Grocery"
        t_nw6 = await _run_turn(scenario_env, query="website లేదు sir", history=[], call_memory=mem2b)
        assert "website కొన్ని నిమిషాల్లోనే ready" in t_nw6["reply"]
        assert "మీ customers website లో కొని pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది sir, మేము commission తీసుకోము." in t_nw6["reply"]

        # B3: purchase_intent = ready_to_buy AFTER demo offer was already accepted -> final confirmation says setup/payment, NEVER demo చూపిస్తా
        mem3 = _new_call_memory()
        mem3["stage"] = 6
        mem3["demo_state"] = "offered"
        mem3["call_state"]["demo_status"] = "offered"
        hist3: List[Dict[str, str]] = []
        await _run_turn(scenario_env, query="హా arrange చేయండి", history=hist3, call_memory=mem3)
        assert mem3["call_state"]["demo_status"] == "accepted"
        await _run_turn(scenario_env, query="Pro plan నచ్చింది, start చేద్దాం", history=hist3, call_memory=mem3)
        await _run_turn(scenario_env, query="రేపు సాయంత్రం ఐదు గంటలకి", history=hist3, call_memory=mem3)
        t_final = await _run_turn(scenario_env, query="Ramesh", history=hist3, call_memory=mem3)
        _print_transcript("TEST 19: Part B All 4 Fixes", "", [t_inc, t_nw, t_final])
        assert mem3["call_state"]["purchase_intent"] == "ready_to_buy"
        assert "setup, payment కోసం నేనే call చేసి help చేస్తా" in t_final["reply"]
        assert "demo చూపిస్తా" not in t_final["reply"]

    asyncio.run(_run())


def test_20_english_latin_complete_questions_plain_jargon_and_veg_regression(scenario_env, monkeypatch: pytest.MonkeyPatch):
    from app.services import sarvam_tts_service as tts_mod

    # 1b: English loanwords in Telugu script are normalized back to English Latin letters before TTS
    tel_loan = "vegetables shop అంటే డైలీ కస్టమర్స్ ఎక్కువ కదా sir, మ్యాన్యువల్ గా చెక్ చేయడానికి time పడుతుందా? మై షాప్‌జీ లో కోడింగ్ నాలెడ్జ్ అవసరం లేదు."
    tts_ready = tts_mod.prepare_for_speech(tel_loan, language="Telugu", for_tts=True)
    assert "daily" in tts_ready and "డైలీ" not in tts_ready
    assert "customers" in tts_ready and "కస్టమర్స్" not in tts_ready
    assert "manually check" in tts_ready and "మ్యాన్యువల్" not in tts_ready
    assert "coding knowledge" in tts_ready and "కోడింగ్" not in tts_ready
    assert "MyShopzzy" in tts_ready and "మై షాప్‌జీ" not in tts_ready

    # 1a/1c comparison helper sanity check (exact + phonetic/numeral + missing-word detection)
    ok_cmp = tts_mod.find_missing_tts_words(
        "MyShopzzy లో మీ vegetables shop కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది.",
        "MyShopzzy-లో మీ vegetables shop-కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది.",
    )
    assert ok_cmp["missing_words"] == []
    drop_cmp = tts_mod.find_missing_tts_words(
        "MyShopzzy లో daily customers orders చూడొచ్చు.",
        "MyShopzzy లో customers చూడొచ్చు.",
    )
    assert "daily" in drop_cmp["missing_words"] and "orders" in drop_cmp["missing_words"]

    # 2: Complete natural questions rule (<4 words or verbless questions caught & expanded)
    assert orch_mod.find_incomplete_agent_questions("రోజుకి ఎన్ని orders?")
    assert orch_mod.find_incomplete_agent_questions("ఏ business sir?")
    assert orch_mod.find_incomplete_agent_questions("Website ఉందా?")
    expanded = orch_mod.ensure_complete_agent_questions("రోజుకి ఎన్ని orders? ఏ business sir? Website ఉందా?", honorific="sir")
    assert "రోజుకి ఎన్ని orders వస్తుంటాయి sir?" in expanded
    assert "మీరు ఏ business చేస్తున్నారు sir?" in expanded
    assert "మీకు ఇప్పటికే ఏమైనా website ఉందా sir?" in expanded
    assert orch_mod.find_incomplete_agent_questions(expanded) == []

    # 3: Unexplained technical jargon check
    assert orch_mod.find_unexplained_jargon_terms("మా దగ్గర POS ఇంకా inventory dashboard integration ఉంది.")
    plain_fixed = orch_mod.explain_technical_jargon_in_plain_words(
        "POS, dashboard, inventory, variants అన్నీ ఉన్నాయి.",
        honorific="sir",
        language="Telugu",
        profile={"business_type": "Vegetables Shop"},
    )
    assert orch_mod.find_unexplained_jargon_terms(plain_fixed) == []

    async def _run():
        # 3b: Feature explanations use plain owner actions + business-tailored examples without bare jargon
        for prof_biz, q_txt, expected_sub in [
            ("Vegetables Shop", "POS ఎలా పనిచేస్తుంది?", "offline గా వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు"),
            ("Vegetables Shop", "Shiprocket delivery ఎలా ఉంటుంది?", "courier ని ఇక్కడ నుంచే book చేయొచ్చు"),
            ("Vegetables Shop", "stock inventory ఎలా చూడాలి?", "ఏ item ఎంత stock ఉందో app లోనే కనిపిస్తుంది"),
            ("Vegetables Shop", "features ఏంటి?", "Tomatoes half kg కి ఒక rate, one kg కి ఒక rate పెట్టొచ్చు"),
            ("Clothing & Apparel", "features ఏంటి?", "S, M, L size కి వేరు వేరు rate పెట్టొచ్చు"),
            ("Jewellery Store", "features ఏంటి?", "rings, chains"),
            ("Vegetables Shop", "coupons ఉంటాయా?", "Offers కోసం discount codes ఇవ్వొచ్చు"),
            ("Vegetables Shop", "abandoned cart అంటే ఏంటి?", "order చేయకుండా వెళ్ళిపోయినవాళ్ళ number కనిపిస్తుంది"),
        ]:
            m_feat = _new_call_memory()
            m_feat["stage"] = 6
            m_feat["force_stage_machine"] = True
            pr_f = orch_mod.get_or_init_customer_profile(m_feat)
            pr_f["business_type"] = prof_biz
            pr_f["has_website"] = "no"
            t_f = await _run_turn(scenario_env, query=q_txt, history=[], call_memory=m_feat)
            _assert_all_fail_rules([t_f])
            assert expected_sub in t_f["reply"], f"Expected {expected_sub!r} in {t_f['reply']!r}"

        # 4: Regression check using exact live customer line "మాది. Vegetable business sir."
        # Even if LLM replies ONLY with a comment (and uses Telugu-script డైలీ) OR stage jumped to 6 while has_website is still unknown
        async def broken_veg_comment_llm(**kwargs):
            yield "vegetables shop అంటే డైలీ stock update చేసుకోవడం చాలా ముఖ్యం sir."

        monkeypatch.setattr(orch_mod, "stream_gemini_chat", broken_veg_comment_llm)

        for start_stage in (3, 6):
            m_reg = _new_call_memory()
            m_reg["stage"] = start_stage
            m_reg["force_stage_machine"] = True
            t_reg = await _run_turn(
                scenario_env,
                query="మాది. Vegetable business sir.",
                history=[
                    {"role": "assistant", "content": "థాంక్యూ sir. మీరు ఏ business చేస్తున్నారు sir?"},
                ],
                call_memory=m_reg,
            )
            _print_transcript(f"TEST 20: Vegetable Regression (start_stage={start_stage})", "", [t_reg])
            _assert_all_fail_rules([t_reg])
            assert "daily" in t_reg["reply"] and "డైలీ" not in t_reg["reply"]
            assert "మీకు ఇప్పటికే ఏమైనా website ఉందా" in t_reg["reply"]
            assert len(re.findall(r"\bsir\b", t_reg["reply"], re.IGNORECASE)) <= 1
            assert t_reg["reply"].count("vegetables shop") == 1

    asyncio.run(_run())


def test_21_stt_hallucination_guard_answer_fit_confused_and_clathing_price(scenario_env, tmp_path, monkeypatch):
    from app.services import sarvam_stt_service as stt_mod

    # 1 & 2: Product/plan/place keyterms removed; debug_audio saving works cleanly
    assert stt_mod.DEFAULT_DOMAIN_KEYTERMS == []
    assert stt_mod.collect_contextual_keyterms(scenario_env) == []
    monkeypatch.setenv("STT_DEBUG_AUDIO_DIR", str(tmp_path / "debug_audio"))
    dbg_wav = stt_mod.save_debug_stt_turn(
        "conv_test_1",
        3,
        b"\x01\x00" * 3200,
        audio_mime="audio/pcm",
        sample_rate=16000,
        transcript="మేము clothing business చేస్తున్నాం sir",
        stt_config={"model": "saaras:v4", "mode": "codemix", "keyterms": []},
        force=True,
    )
    assert dbg_wav and (tmp_path / "debug_audio" / "conv_test_1_3.wav").is_file()

    # 3: Exact hallucinated STT line triggers low-confidence detector
    h_text = "మేము. MyShopzzy Pro Plan Advance Plan International Plan."
    is_h, h_reason = stt_mod.detect_stt_hallucination(
        h_text,
        last_question_asked="మీరు ఏ business చేస్తున్నారు sir?",
        duration_seconds=1.9,
    )
    assert is_h and h_reason

    async def _run():
        # 3b: Orchestrator ignores hallucination cleanly and asks business again naturally
        m_hal = _new_call_memory()
        m_hal["stage"] = 3
        m_hal["last_goal_label"] = "STAGE_3_BUSINESS"
        m_hal["used_questions"] = ["మీరు ఏ business చేస్తున్నారు sir?"]
        m_hal["call_state"]["last_question_asked"] = "మీరు ఏ business చేస్తున్నారు sir?"
        m_hal["last_stt_duration_seconds"] = 1.9
        t_hal = await _run_turn(scenario_env, query=h_text, history=[], call_memory=m_hal)
        assert t_hal["stage_label"] == "STT_LOW_CONFIDENCE_REPEAT"
        assert m_hal["customer_profile"].get("business_type") is None
        assert "Sorry, సరిగ్గా వినపడలేదు. మీరు ఏ business చేస్తున్నారు sir?" in t_hal["reply"]
        assert len(re.findall(r"\bsir\b", t_hal["reply"], re.IGNORECASE)) <= 1

        # 4: Answer must fit the question -> off-topic non-answer re-asks in DIFFERENT words without changing topic
        m_fit = _new_call_memory()
        m_fit["stage"] = 3
        m_fit["last_goal_label"] = "STAGE_3_BUSINESS"
        prev_biz_q = "మీరు ఏ business చేస్తున్నారు sir?"
        m_fit["used_questions"] = [prev_biz_q]
        m_fit["call_state"]["last_question_asked"] = prev_biz_q
        t_fit = await _run_turn(scenario_env, query="అది మామూలే కదా sir", history=[], call_memory=m_fit)
        _assert_all_fail_rules([t_fit])
        assert t_fit["stage_label"] == "REASK_BUSINESS"
        assert t_fit["reply"] != prev_biz_q
        assert m_fit["customer_profile"].get("business_type") is None
        assert "?" in t_fit["reply"]

        # 5: Confused customer recovery across English + Telugu phrases
        for phrase in ("I can't understand", "ఏం మాట్లాడుతున్నారు?", "అర్థం కాలేదు"):
            m_conf = _new_call_memory()
            m_conf["stage"] = 3
            t_conf = await _run_turn(scenario_env, query=phrase, history=[], call_memory=m_conf)
            _assert_all_fail_rules([t_conf])
            assert t_conf["stage_label"] == "CONFUSED_RECOVERY"
            assert t_conf["reply"] == "Sorry sir, confusion అయింది. మీరు ఏ business చేస్తున్నారో ఒకసారి చెప్తారా?"

        # 6: Multi-part "Clathing business. Okay, price ఎంత?" -> saves Clothing & Apparel, gives price, asks website
        m_multi = _new_call_memory()
        m_multi["stage"] = 3
        t_multi = await _run_turn(
            scenario_env,
            query="Clathing business. Okay, price ఎంత?",
            history=[{"role": "assistant", "content": "మీరు ఏ business చేస్తున్నారు sir?"}],
            call_memory=m_multi,
        )
        _print_transcript("TEST 21: Clathing + Price Multi-Part", "", [t_hal, t_fit, t_multi])
        _assert_all_fail_rules([t_multi])
        assert m_multi["customer_profile"].get("business_type") == "Clothing & Apparel"
        assert "one thousand nine hundred ninety-nine" in t_multi["reply"].lower()
        assert "two thousand nine hundred ninety-nine" in t_multi["reply"].lower()
        assert "మీకు ఇప్పటికే ఏమైనా website ఉందా sir?" in t_multi["reply"]

    asyncio.run(_run())


def test_22_history_matches_tts_and_ui_transcript_exact(scenario_env, monkeypatch: pytest.MonkeyPatch):
    """Ensure saved history, UI ai_response, and TTS sent_segments are identical even when reaction prefix & GOAL_DISCOVER_WEBSITE question are appended."""
    import time as _time
    from types import SimpleNamespace
    import uuid as _uuid
    from app.api.routes import voice_ws as ws_mod
    from app.services import sarvam_tts_service as tts_mod

    # Simulate Gemini emitting only a remark without asking website during GOAL_DISCOVER_WEBSITE
    async def veg_comment_no_website_q(**kwargs):
        yield "Super sir. Vegetables shop అయితే రోజూ customers ఎక్కువ ఉంటారు కాబట్టి online presence చాలా ముఖ్యం sir."

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", veg_comment_no_website_q)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "")  # exercise real reaction_prefix / WS paths cleanly
    monkeypatch.setattr(
        ws_mod,
        "get_cached_reaction_wav_chunks",
        lambda react_text, **kw: ([b"RIFF" + b"\x00" * 60], tts_mod.get_unified_voice_config(language="Telugu")),
    )
    monkeypatch.setattr(
        ws_mod,
        "synthesize_sarvam_tts",
        lambda *a, **kw: None,
    )

    ws_sent_to_tts: List[str] = []

    async def fake_ws_stream(seg_iter, **kwargs):
        async for seg in seg_iter:
            ws_sent_to_tts.append(seg)
            yield (b"\x01\x00" * 12000, "audio/wav", "kavitha_te_conversation")

    async def fake_synth_rest(text, **kwargs):
        ws_sent_to_tts.append(text)
        return SimpleNamespace(
            provider="sarvam",
            media_type="audio/wav",
            voice_id="kavitha_te_conversation",
            sample_rate=22050,
            latency_ms=12.0,
            audio_bytes=b"RIFF" + b"\x00" * 200,
        )

    persisted_rows: List[str] = []

    async def fake_persist(**kwargs):
        persisted_rows.append(kwargs["ai_text"])
        return _uuid.uuid4()

    class _FakeSettings:
        memory_enabled = True
        ai_model = "gemini-2.5-flash"
        max_tokens = 200
        temperature = 0.4
        speech_pace = 0.96
        rag_top_k = 3
        human_transfer_enabled = True
        redis_session_ttl_mins = 60
        memory_window_turns = 12

    monkeypatch.setattr(ws_mod, "stream_sarvam_tts_websocket", fake_ws_stream)
    monkeypatch.setattr(ws_mod, "synthesize_sarvam_tts", fake_synth_rest)
    monkeypatch.setattr(ws_mod, "_persist_turn_messages", fake_persist)
    monkeypatch.setattr(ws_mod, "get_sarvam_tts_status", lambda: {"ready": True, "provider": "sarvam"})
    monkeypatch.setattr(ws_mod.SettingsService, "get_cached_default", lambda self: _FakeSettings())
    monkeypatch.setattr(ws_mod, "SessionLocal", lambda: scenario_env)
    monkeypatch.setattr(ws_mod, "resolve_active_cloned_voice", lambda _db: None)

    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 3
        mem["force_stage_machine"] = True
        conv_id = _uuid.uuid4()
        ws_mod.session_memory.clear(str(conv_id))
        ws_mod.session_memory.append_turn(
            str(conv_id),
            role="assistant",
            content="థాంక్యూ sir. మీరు ఏ business చేస్తున్నారు?",
        )
        ws_events: List[Dict[str, Any]] = []
        reg: Dict[str, Dict[str, Any]] = {}

        async def fake_send(payload: Dict[str, Any]) -> None:
            ws_events.append(payload)

        await ws_mod._execute_streaming_query(
            safe_send=fake_send,
            conversation_id=conv_id,
            customer_scope_id=None,
            user_text="మేము vegetable business చేస్తున్నామండి",
            requested_language="Telugu",
            resolved_language="Telugu",
            detected_code="te-IN",
            fallback_language="Telugu",
            active_tts_provider="sarvam",
            active_voice_id="kavitha_te_conversation",
            utterance_id="utt-sync-1",
            turn_seq=2,
            turn_started_at=_time.perf_counter(),
            stt_ms=45.0,
            is_cancelled=lambda: False,
            call_memory=mem,
            turn_playback_registry=reg,
        )
        ai_resp = [e for e in ws_events if e.get("type") == "ai_response"][-1]
        tts_text_joined = " ".join(reg["utt-sync-1"]["sent_segments"]).strip()
        assert persisted_rows, "Persisted history row missing"
        saved_hist = persisted_rows[-1]
        assert saved_hist == tts_text_joined, f"History != TTS: {saved_hist!r} vs {tts_text_joined!r}"
        assert ai_resp["text"] == tts_text_joined, f"UI ai_response != TTS: {ai_resp['text']!r} vs {tts_text_joined!r}"
        assert "website ఉందా" in saved_hist, f"Website question missing from history: {saved_hist!r}"
        assert "website ఉందా" in mem["call_state"].get("last_question_asked", "")

    asyncio.run(_run())


def test_23_offline_shop_billing_and_stock_explanation(scenario_env):
    """Mentioning an offline/physical shop explains app billing + unified online/offline stock once."""
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 5
        mem["no_website_pitched"] = True
        mem["step5_pitched"] = True
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Vegetables Shop"
        prof["has_website"] = "no"
        hist = [
            {"role": "assistant", "content": "మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు sir?"},
        ]
        t_off = await _run_turn(
            scenario_env,
            query="Orders WhatsApp through తీసుకుంటున్నామండి ఇప్పుడు and offline shop. Shop కూడా ఉంది.",
            history=hist,
            call_memory=mem,
        )
        _print_transcript("TEST 23: Offline Shop Billing & Unified Stock", "", [t_off])
        _assert_all_fail_rules([t_off])
        assert mem["customer_profile"]["has_physical_shop"] is True
        assert "shop" in (mem["customer_profile"].get("sales_channels") or [])
        assert "WhatsApp" in (mem["customer_profile"].get("sales_channels") or [])
        assert "మీ shop కి వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు" in t_off["reply"]
        assert "Shop లో అమ్మినా, online లో అమ్మినా ఏ item ఎంత stock ఉందో ఒకే చోట కనిపిస్తుంది." in t_off["reply"]
        assert mem.get("offline_shop_explained") is True

        # Answering daily orders next saves "50" and NEVER repeats the offline-shop monologue or re-asks orders
        t_50 = await _run_turn(scenario_env, query="50", history=hist, call_memory=mem)
        assert mem["customer_profile"].get("orders_per_day") == "50"
        assert "ఏ item ఎంత stock ఉందో" not in t_50["reply"]

    asyncio.run(_run())


def test_24_name_extraction_all_variants(scenario_env):
    """All 4 Telugu/English name forms extract cleanly as 'Lokesh' without saving intro words like 'నా పేరు'."""
    cases = [
        ("నా పేరు. Lokesh.", "Lokesh"),
        ("My name is Lokesh", "Lokesh"),
        ("Lokesh sir", "Lokesh"),
        ("నేను Lokesh", "Lokesh"),
    ]
    for raw_utt, expected in cases:
        got = orch_mod.extract_clean_customer_name_from_utterance(raw_utt)
        assert got == expected, f"Expected {expected!r} for {raw_utt!r}, got {got!r}"

    async def _run():
        for raw_utt, expected in cases:
            mem = _new_call_memory()
            mem["stage"] = 7
            mem["demo_state"] = "step_ask_name"
            mem["call_state"]["demo_status"] = "accepted"
            mem["demo_booking"] = {
                "date": datetime(2026, 12, 15).date(),
                "iso_date": "2026-12-15",
                "weekday": "Tuesday",
                "date_label": "15 December",
                "spoken_day_date": "రేపు మంగళవారం 15 December",
                "is_today": False,
                "is_tomorrow": True,
                "time_label": "5:00 PM",
                "time_24h": "17:00",
                "spoken_time_natural": "సాయంత్రం ఐదు గంటలకి",
            }
            t_nm = await _run_turn(scenario_env, query=raw_utt, history=[], call_memory=mem)
            assert mem["customer_profile"].get("name") == expected
            assert mem["demo_booking"].get("name") == expected
            assert f"{expected} గారు" in t_nm["reply"]
            assert "నా పేరు గారు" not in t_nm["reply"]

    asyncio.run(_run())


def test_25_hello_stays_telugu_and_continues_flow(scenario_env):
    """'Hello' during an anchored Telugu call responds in Telugu ('హా sir, వినపడుతుంది.') and continues pending step."""
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 6
        mem["demo_state"] = "offered"
        mem["demo_offered"] = True
        mem["call_state"]["call_language"] = "Telugu"
        mem["call_state"]["demo_status"] = "offered"
        offer_q = "Sir, ఒకసారి free demo చూస్తే మీకు బాగా అర్థమవుతుంది. మీ vegetables shop కి ఎలా పనిచేస్తుందో చూపిస్తాం. చూస్తారా sir?"
        mem["call_state"]["last_question_asked"] = offer_q
        mem["used_questions"] = [offer_q]
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Vegetables Shop"
        prof["has_website"] = "no"
        prof["sales_channels"] = ["WhatsApp", "shop"]
        prof["orders_per_day"] = "50"
        t_hi = await _run_turn(scenario_env, query="Hello", history=[{"role": "assistant", "content": offer_q}], call_memory=mem)
        _print_transcript("TEST 25: 'Hello' Language Continuity", offer_q, [t_hi])
        _assert_all_fail_rules([t_hi])
        assert t_hi["language"] == "Telugu"
        assert "హా sir, వినపడుతుంది." in t_hi["reply"]
        assert "Yes sir, I can hear you" not in t_hi["reply"]
        assert "demo" in t_hi["reply"].lower()
        assert "ఎన్ని orders" not in t_hi["reply"].lower()
        assert mem["call_state"]["demo_status"] == "offered"

    asyncio.run(_run())


def test_26_complete_answer_fast_vs_unfinished_vad_and_latency(scenario_env):
    """Complete answers like 'లేదు sir website.' never take 8.7s delay (<1.5s) and VAD rule only holds unfinished fragments."""
    hook_text = (Path(__file__).resolve().parents[2] / "src" / "hooks" / "useVoiceAssistant.js").read_text(encoding="utf-8")
    assert "words.length === 1 && !_COMPLETE_SINGLE_WORD_RE.test(s)" in hook_text
    # Ensure complete 3-word answer like "లేదు sir website." is classified discovery_reply (no RAG) and < 1.5s
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 4
        mem["last_goal_label"] = "GOAL_DISCOVER_WEBSITE"
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Vegetables Shop"
        t_fast = await _run_turn(
            scenario_env,
            query="లేదు sir website.",
            history=[{"role": "assistant", "content": "మీకు ఇప్పటికే ఏమైనా website ఉందా sir?"}],
            call_memory=mem,
        )
        assert mem["customer_profile"]["has_website"] == "no"
        assert t_fast["latency_ms"] < 1500.0, f"Slow turn detected: {t_fast['latency_ms']} ms"
        assert "website కొన్ని నిమిషాల్లోనే ready అవుతుంది" in t_fast["reply"]

    asyncio.run(_run())


def test_27_full_live_transcript_replay_and_latency(scenario_env):
    """Replay the full real customer call lines in order and verify history==TTS, no repeats, offline shop, Lokesh, and <1.5s latency."""
    async def _run():
        mem = _new_call_memory()
        opening = orch_mod.build_initial_greeting(language="Telugu")
        orch_mod.record_call_phrases(opening, mem)
        mem["stage"] = 1
        hist = [{"role": "assistant", "content": opening}]
        lines = [
            "హా చెప్పండి",
            "మేము vegetable business చేస్తున్నామండి",
            "లేదు sir website.",
            "Orders WhatsApp through తీసుకుంటున్నామండి ఇప్పుడు and offline shop. Shop కూడా ఉంది.",
            "50",
            "features ఏంటి?",
            "Hello",
            "సరే arrange చేయండి",
            "రేపు 5 o'clock కి చేయండి",
            "నా పేరు. Lokesh.",
        ]
        turns: List[Dict[str, Any]] = []
        for idx, u in enumerate(lines):
            # When "features ఏంటి?" has been answered in turn idx=5, offer demo naturally before "Hello" (simulating live offer state)
            t_res = await _run_turn(scenario_env, query=u, history=hist, call_memory=mem)
            turns.append(t_res)
            if idx == 5 and mem["call_state"]["demo_status"] == "not_offered":
                offer_msg = "Sir, ఒకసారి free demo చూస్తే మీకు బాగా అర్థమవుతుంది. మీ vegetables shop కి ఎలా పనిచేస్తుందో చూపిస్తాం. చూస్తారా sir?"
                mem["demo_state"] = "offered"
                mem["demo_offered"] = True
                mem["call_state"]["demo_status"] = "offered"
                mem["call_state"]["last_question_asked"] = offer_msg
                hist.append({"role": "assistant", "content": offer_msg})

        _print_transcript("TEST 27: Full Live Call Replay", opening, turns)
        _assert_all_fail_rules(turns)

        max_ms = max(t["latency_ms"] for t in turns)
        slow_turn = max(turns, key=lambda t: t["latency_ms"])
        print(f"REPLAY_MAX_TURN_LATENCY_MS={max_ms} (turn={slow_turn['user']!r})")
        assert max_ms < 1500.0, f"Turn {slow_turn['user']!r} took {max_ms} ms (>= 1500ms)"

        # Every turn's assistant text in history matches streamed delta text exact
        hist_ai = [m["content"] for m in hist if m["role"] == "assistant"][1:]
        assert turns[1]["reply"] in hist_ai
        assert "మీకు ఇప్పటికే ఏమైనా website ఉందా" in turns[1]["reply"]
        assert sum(1 for t in turns if "website కొన్ని నిమిషాల్లోనే ready అవుతుంది" in t["reply"]) == 1
        assert "మీ shop కి వచ్చి కొనేవాళ్ళకి కూడా ఇదే app లో bill generate చేయొచ్చు" in turns[3]["reply"]
        assert "ఏ item ఎంత stock ఉందో ఒకే చోట కనిపిస్తుంది" in turns[3]["reply"]
        assert sum(1 for t in turns if "రోజుకి" in t["reply"] and "orders" in t["reply"]) <= 1
        assert mem["customer_profile"]["orders_per_day"] == "50"
        assert turns[6]["language"] == "Telugu" and "హా sir, వినపడుతుంది." in turns[6]["reply"]
        assert mem["customer_profile"]["name"] == "Lokesh"
        assert mem["demo_booking"]["name"] == "Lokesh"
        assert "Lokesh గారు" in turns[-1]["reply"]

    asyncio.run(_run())


def test_28_live_stt_no_hints_raw_logging_and_hallucination_guard(scenario_env, monkeypatch, caplog):
    """Verify STT sends zero keyterms/prompts/hints in both REST and WS live paths, logs raw config/response, and blocks KB-token hallucinations."""
    import logging
    from types import SimpleNamespace
    from app.services import sarvam_stt_service as stt_mod

    halluc_line = (
        "మేము. MyShopzzy-లో Advance Plan, Pro Plan, COD, Shipmozo, "
        "International Plan, GST, Web Voice Visitor, Web, Voice, Visitor, Structured."
    )

    # 1. All 10 KB/hallucination terms recognized (>= 2 triggers guard)
    for sample in (
        halluc_line,
        "COD Shipmozo Structured",
        "GST Visitor",
        "MyShopzzy International Plan",
    ):
        flag, reason = stt_mod.detect_stt_hallucination(
            sample,
            last_question_asked="మీరు ఏ business చేస్తున్నారు sir?",
            duration_seconds=1.9,
        )
        assert flag, f"Expected hallucination guard on {sample!r}"
        assert reason and "kb_hallucination" in reason

    # 2. Verify live STT REST + WS request kwargs omit ALL keyterms/prompts/hints even if legacy callers pass keyterms=[...]
    captured_rest_kwargs: List[Dict[str, Any]] = []
    captured_ws_kwargs: List[Dict[str, Any]] = []

    class MockSpeechToText:
        async def transcribe(self, **kwargs):
            captured_rest_kwargs.append(dict(kwargs))
            return SimpleNamespace(transcript="మేము clothing business చేస్తున్నాం sir.", language_code="te-IN")

    class MockWsConn:
        def __init__(self, kw: Dict[str, Any]):
            self.kw = kw

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

        def __aiter__(self):
            async def _gen():
                yield {"type": "data", "data": {"transcript": "మేము clothing business చేస్తున్నాం sir.", "language_code": "te-IN"}}
            return _gen()

        async def transcribe(self, **kwargs):
            return None

        async def flush(self):
            return None

    class MockWsStreaming:
        def connect(self, **kwargs):
            captured_ws_kwargs.append(dict(kwargs))
            return MockWsConn(kwargs)

    class MockClient:
        def __init__(self, **kwargs):
            self.speech_to_text = MockSpeechToText()
            self.speech_to_text_streaming = MockWsStreaming()

    monkeypatch.setattr(stt_mod, "AsyncSarvamAI", MockClient)
    monkeypatch.setattr(stt_mod.settings, "SARVAM_API_KEY", "test_key_redacted")
    stt_mod._SARVAM_STT_CLIENTS.clear()

    clip_path = Path(__file__).resolve().parents[2] / "debug_audio" / "sample_cust_09_clothing.wav"
    assert clip_path.is_file()
    clip_bytes = clip_path.read_bytes()

    async def _run():
        with caplog.at_level(logging.INFO, logger="heits.sarvam_stt"):
            res_rest = await stt_mod.transcribe_sarvam_audio(
                clip_bytes,
                language="Telugu",
                keyterms=["MyShopzzy", "Pro Plan", "Web Voice Visitor"],
                input_audio_codec="wav",
            )
            assert res_rest["raw_transcript"] == "మేము clothing business చేస్తున్నాం sir."
            assert captured_rest_kwargs, "REST STT not invoked"
            for forbidden in ("keyterms", "prompt", "hotwords", "vocabulary", "boosting", "hints"):
                assert forbidden not in captured_rest_kwargs[-1]

            async with stt_mod.SarvamStreamingSttSession(
                language="Telugu",
                keyterms=["MyShopzzy", "Pro Plan", "Web Voice Visitor"],
                sample_rate=16000,
                input_audio_codec="pcm_s16le",
            ) as sess:
                await sess.send_audio(b"\x01\x00" * 1600, encoding="audio/wav", sample_rate=16000)
                ws_txt, _ws_lang = await sess.flush_and_collect(timeout_seconds=1.0)
                assert ws_txt == "మేము clothing business చేస్తున్నాం sir."
            assert captured_ws_kwargs, "WS STT not invoked"
            for forbidden in ("keyterms", "prompt", "hotwords", "vocabulary", "boosting", "hints"):
                assert forbidden not in captured_ws_kwargs[-1]

        log_joined = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "STT_RAW_REQUEST_CONFIG path=rest" in log_joined
        assert "STT_RAW_RESPONSE path=rest" in log_joined
        assert "STT_RAW_REQUEST_CONFIG path=ws_stream" in log_joined
        assert "STT_RAW_RESPONSE path=ws_stream" in log_joined

        # 3. End-to-end live turn check: hallucinated transcript right after business question MUST reply cleanly and never mutate profile
        mem = _new_call_memory()
        mem["stage"] = 3
        mem["last_goal_label"] = "STAGE_3_BUSINESS"
        mem["call_state"]["call_language"] = "Telugu"
        mem["call_state"]["last_question_asked"] = "మీరు ఏ business చేస్తున్నారు sir?"
        mem["used_questions"] = ["మీరు ఏ business చేస్తున్నారు sir?"]
        mem["last_stt_duration_seconds"] = 1.9
        t_blocked = await _run_turn(scenario_env, query=halluc_line, history=[], call_memory=mem)
        assert t_blocked["stage_label"] == "STT_LOW_CONFIDENCE_REPEAT"
        assert t_blocked["reply"] == "Sorry, సరిగ్గా వినపడలేదు. మీరు ఏ business చేస్తున్నారు sir?"
        assert mem["customer_profile"].get("business_type") is None

    asyncio.run(_run())


def test_29_natural_telugu_times_no_repeat_clothing_words_and_demo_accept_price(scenario_env):
    """Verify natural Telugu times (3:30, 5:00, 11:15, 4:45), Fan->Plan alias, no repeats, and clothing shop wording."""
    from datetime import date
    from zoneinfo import ZoneInfo

    fixed_now = datetime(2026, 12, 15, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    tom = date(2026, 12, 16)

    cases = [
        ("సాయంత్రం 3:30 కి చేయండి", "మధ్యాహ్నం మూడున్నరకి", "మధ్యాహ్నం మూడున్నరకి"),
        ("రేపు 5:00 కి చేయండి", "సాయంత్రం ఐదు గంటలకి", "సాయంత్రం ఐదు గంటలకి"),
        ("రేపు 11:15 కి చేయండి", "పొద్దున పదకొండుంబావుకి", "పొద్దున పదకొండుంబావుకి"),
        ("రేపు 4:45 కి చేయండి", "సాయంత్రం ఐదుకి పావు తక్కువ", "సాయంత్రం ఐదుకి పావు తక్కువ"),
        ("రేపు 3:20 కి చేయండి", "మధ్యాహ్నం మూడు ఇరవైకి", "మధ్యాహ్నం మూడు ఇరవైకి"),
    ]
    for txt, expected_nat, expected_loc in cases:
        res = orch_mod.resolve_demo_time_ist(txt, target_date=tom, now_ist=fixed_now, honorific="sir", language="Telugu")
        assert res["status"] == "valid", f"Time failed for {txt}: {res}"
        nat = res["spoken_time_natural"]
        assert nat == expected_nat, f"Expected {expected_nat!r}, got {nat!r} for {txt}"
        assert not re.search(r"[0-9A-Za-z]", nat), f"English/digits found in Telugu time {nat!r}"
        assert orch_mod._te_time_loc(nat) == expected_loc

    async def _run():
        # 1. After interruption + unclear STT "Difference Sir. Fans-కి.", reply stays Telugu (never English fallback)
        mem = _new_call_memory()
        mem["stage"] = 6
        mem["call_state"]["call_language"] = "Telugu"
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Clothing & Apparel"
        prof["has_website"] = "no"
        prof["sales_channels"] = ["WhatsApp"]

        hist = [
            {"role": "assistant", "content": "Pro లోనే online store, shop billing అన్నీ వస్తాయి sir."},
        ]
        t_first_diff = await _run_turn(scenario_env, query="Difference?", history=hist, call_memory=mem)
        assert t_first_diff["language"] == "Telugu"
        assert "Pro" in t_first_diff["reply"] and "Advance" in t_first_diff["reply"]

        hist.append({"role": "assistant", "content": "Sir, Pro లోనే online store... [interrupted]"})
        t_repeat_fans = await _run_turn(scenario_env, query="Difference Sir. Fans-కి.", history=hist, call_memory=mem)
        assert t_repeat_fans["language"] == "Telugu"
        assert t_repeat_fans["reply"].startswith("Simple గా చెప్పాలంటే sir")
        assert "Sir, Pro already includes" not in t_repeat_fans["reply"]

        # 2. Clothing shop spoken instead of "clothing and apparel", plus clear money line
        assert "clothing and apparel" not in orch_mod._sanitize_voice_text_rules("మీ clothing & apparel కి website", honorific="sir", language="Telugu").lower()
        assert "clothing shop" in orch_mod._sanitize_voice_text_rules("మీ clothing & apparel కి website", honorific="sir", language="Telugu").lower()

        # 3. Exact line "ఆ చేయండి Sir కానీ... price ఎంత sir?" when demo offered -> price + accepted + ask time + never re-offer
        mem_acc = _new_call_memory()
        mem_acc["stage"] = 6
        mem_acc["demo_state"] = "offered"
        mem_acc["demo_offered"] = True
        mem_acc["call_state"]["demo_status"] = "offered"
        mem_acc["call_state"]["call_language"] = "Telugu"
        p_acc = orch_mod.get_or_init_customer_profile(mem_acc)
        p_acc["business_type"] = "Clothing & Apparel"
        p_acc["has_website"] = "no"
        p_acc["sales_channels"] = ["WhatsApp"]
        hist_acc = [
            {"role": "assistant", "content": "మీ clothing shop కి demo చూస్తారా sir?"},
        ]
        t_acc = await _run_turn(scenario_env, query="ఆ చేయండి Sir కానీ... price ఎంత sir?", history=hist_acc, call_memory=mem_acc)
        assert mem_acc["call_state"]["demo_status"] == "accepted"
        assert "one thousand nine hundred ninety-nine rupees" in t_acc["reply"]
        assert "two thousand nine hundred ninety-nine" in t_acc["reply"]
        assert "చూస్తారా" not in t_acc["reply"]
        assert ("రోజు" in t_acc["reply"] or "time" in t_acc["reply"].lower())
        assert len(t_acc["reply"].split()) <= 45

    asyncio.run(_run())


def test_30_full_regression_replay_clothing_fans_demo_accept_330(scenario_env):
    """Replay this call's failure path end-to-end: clothing -> no website -> Difference -> interrupt+Fans -> demo accept+price -> 3:30 -> Lokesh."""
    async def _run():
        mem = _new_call_memory()
        opening = orch_mod.build_initial_greeting(language="Telugu")
        orch_mod.record_call_phrases(opening, mem)
        mem["stage"] = 1
        hist = [{"role": "assistant", "content": opening}]

        t1 = await _run_turn(scenario_env, query="హా చెప్పండి", history=hist, call_memory=mem)
        t2 = await _run_turn(scenario_env, query="మాది clothing business sir", history=hist, call_memory=mem)
        t3 = await _run_turn(scenario_env, query="లేదు sir website లేదు.", history=hist, call_memory=mem)
        t4 = await _run_turn(scenario_env, query="Difference?", history=hist, call_memory=mem)
        # Simulate customer interrupting previous AI explanation
        hist.append({"role": "assistant", "content": t4["reply"][:35] + " [interrupted]"})
        t5 = await _run_turn(scenario_env, query="Difference Sir. Fans-కి.", history=hist, call_memory=mem)

        # Agent offers demo, customer replies with exact combined acceptance + price question
        offer_msg = "మీ clothing shop కి website ఎలా వస్తుందో ఒకసారి free demo చూస్తారా sir?"
        mem["demo_state"] = "offered"
        mem["demo_offered"] = True
        mem["call_state"]["demo_status"] = "offered"
        hist.append({"role": "assistant", "content": offer_msg})

        t6 = await _run_turn(scenario_env, query="ఆ చేయండి Sir కానీ... price ఎంత sir?", history=hist, call_memory=mem)
        t7 = await _run_turn(scenario_env, query="రేపు సాయంత్రం 3:30 కి చేయండి", history=hist, call_memory=mem)
        t8 = await _run_turn(scenario_env, query="Lokesh", history=hist, call_memory=mem)

        turns = [t1, t2, t3, t4, t5, t6, t7, t8]
        _print_transcript("TEST 30: Clothing + Fans + DemoAccept+Price + 3:30 Replay", opening, turns)
        _assert_all_fail_rules(turns)

        for tr in turns:
            assert tr["language"] == "Telugu", f"Switched out of Telugu on turn {tr}"
            assert "clothing and apparel" not in tr["reply"].lower()
            assert "thirty" not in tr["reply"].lower()

        assert "మీ customers website లో కొని pay చేసిన డబ్బు నేరుగా మీ bank account కే వస్తుంది sir, మేము commission తీసుకోము." in t3["reply"]
        assert t5["reply"].startswith("Simple గా చెప్పాలంటే sir")
        assert mem["call_state"]["demo_status"] in {"accepted", "booked"}
        assert "one thousand nine hundred ninety-nine rupees" in t6["reply"]
        assert "మూడున్నరకి" in t7["reply"]
        assert "మూడున్నరకి" in t8["reply"]
        assert mem["customer_profile"]["name"] == "Lokesh"
        assert mem["call_state"]["demo_status"] == "booked"

    asyncio.run(_run())


def test_31_part3_human_tone_and_part4_offline_whatsapp_bug(scenario_env, monkeypatch: pytest.MonkeyPatch):
    """Verify Part 3 (honorific/name/emotion/AI-identity human tone rules) & Part 4 ('offline-లో shop and WhatsApp-లో' business_type guard)."""
    from types import SimpleNamespace
    # --- Part 4: "offline-లో shop and WhatsApp-లో" must never corrupt business_type ---
    lbl, spoken = orch_mod.extract_business_type_label("offline-లో shop and WhatsApp-లో")
    assert lbl == "Retail Business" and spoken == "shop"
    assert orch_mod._is_invalid_business_type("offline లో and -లో") is True
    assert orch_mod._is_invalid_business_type("WhatsApp and website") is True
    assert orch_mod._format_business_slot("offline లో and -లో") == "shop"
    assert orch_mod._format_business_slot("offline లో shop and WhatsApp-లో") == "shop"

    bad_prof = {"business_type": "Clothing & Apparel"}
    orch_mod._merge_customer_profile(bad_prof, {"business_type": "offline లో and -లో"})
    assert bad_prof["business_type"] == "Clothing & Apparel"

    async def _run():
        # 1) After clothing business + no website, channel reply "offline-లో shop and WhatsApp-లో" keeps Clothing & Apparel and speaks clean shop phrasing
        mem = _new_call_memory()
        mem["stage"] = 1
        hist = [{"role": "assistant", "content": orch_mod.build_initial_greeting(language="Telugu")}]
        await _run_turn(scenario_env, query="హా చెప్పండి", history=hist, call_memory=mem)
        await _run_turn(scenario_env, query="మాది clothing business sir", history=hist, call_memory=mem)
        await _run_turn(scenario_env, query="లేదు sir website లేదు.", history=hist, call_memory=mem)
        t_ch = await _run_turn(scenario_env, query="offline-లో shop and WhatsApp-లో", history=hist, call_memory=mem)
        assert mem["customer_profile"]["business_type"] == "Clothing & Apparel"
        assert "offline లో" not in t_ch["reply"] and "-లో కి" not in t_ch["reply"]
        assert "WhatsApp" in mem["customer_profile"]["sales_channels"]
        assert "shop" in mem["customer_profile"]["sales_channels"]

        # 2) Even if business_type was empty, "offline-లో shop and WhatsApp-లో" never sets invalid business_type
        mem_fresh = _new_call_memory()
        mem_fresh["stage"] = 6
        mem_fresh["last_goal_label"] = "GOAL_DISCOVER_CHANNELS"
        hist_f: List[Dict[str, str]] = []
        t_f = await _run_turn(scenario_env, query="offline-లో shop and WhatsApp-లో", history=hist_f, call_memory=mem_fresh)
        assert mem_fresh["customer_profile"].get("business_type") is None
        assert "offline లో and -లో" not in t_f["reply"]
        assert "మీ మీ shop" not in t_f["reply"]

        # --- Part 3: System prompt & runtime honorific/name/reaction/AI-identity checks ---
        mem_tone = _new_call_memory()
        mem_tone["assistant_turn_count"] = 2
        mem_tone["last_honorific_turn"] = 2
        mem_tone["customer_first_name"] = "Lokesh"
        mem_tone["name_used_count"] = 1
        mem_tone["last_name_turn"] = 2
        prompt_cooldown = orch_mod._build_call_agent_system_prompt(
            route="company_specific",
            lang_instruction="Speak Tenglish.",
            language="Telugu",
            channel="web",
            app_settings=SimpleNamespace(custom_system_prompt="", temperature=0.5, max_tokens=200, human_transfer_enabled=True),
            identity_verified=False,
            customer_name="Lokesh",
            honorific="sir",
            response_mode="short",
            call_memory=mem_tone,
        )
        assert "SPEAKING STYLE (HYDERABAD TENGLISH FOR SARVAM BULBUL TTS)" in prompt_cooldown
        assert "AT MOST once every 2-3 turns" in prompt_cooldown
        assert "STRICTLY DO NOT say 'sir', 'madam', or 'అండి' in this turn" in prompt_cooldown
        assert "EXAMPLES:" in prompt_cooldown
        assert "RULES:" in prompt_cooldown
        assert "ZERO Hindi words" in prompt_cooldown
        assert "HONEST AI IDENTITY RULE" in prompt_cooldown

        # After 3 turns gap, name & honorific are invited again naturally
        mem_tone["assistant_turn_count"] = 5
        prompt_ready = orch_mod._build_call_agent_system_prompt(
            route="company_specific",
            lang_instruction="Speak Tenglish.",
            language="Telugu",
            channel="web",
            app_settings=SimpleNamespace(custom_system_prompt="", temperature=0.5, max_tokens=200, human_transfer_enabled=True),
            identity_verified=False,
            customer_name="Lokesh",
            honorific="sir",
            response_mode="short",
            call_memory=mem_tone,
        )
        assert "Lokesh గారు" in prompt_ready

        # Runtime pacing: LLM replies with "sir" every turn get capped to <=1 per turn and spaced every 2-3 turns
        async def _multi_sir_llm(**kwargs):
            yield "అయ్యో, అది చాలా కష్టమే కదా sir! మీలాంటి shops కి ఇది చాలా use అవుతుంది sir."

        monkeypatch.setattr(orch_mod, "stream_gemini_chat", _multi_sir_llm)
        mem_rt = _new_call_memory()
        mem_rt["stage"] = 6
        hist_rt: List[Dict[str, str]] = []
        r1 = await _run_turn(scenario_env, query="రోజూ messages చాలా వస్తున్నాయి", history=hist_rt, call_memory=mem_rt)
        assert len(re.findall(r"\bsir\b", r1["reply"], re.IGNORECASE)) <= 1
        assert "అయ్యో" in " ".join(mem_rt.get("used_reactions") or [])

        # Turn right after honorific turn strips "sir" on cooldown & avoids reusing the same reaction
        async def _repeat_rx_llm(**kwargs):
            yield "అయ్యో, అది చాలా కష్టమే కదా sir! నేను personally help చేస్తా sir."

        monkeypatch.setattr(orch_mod, "stream_gemini_chat", _repeat_rx_llm)
        r2 = await _run_turn(scenario_env, query="అవును stock కూడా miss అవుతోంది", history=hist_rt, call_memory=mem_rt)
        assert len(re.findall(r"\bsir\b", r2["reply"], re.IGNORECASE)) == 0
        assert not r2["reply"].startswith("అయ్యో, అది చాలా కష్టమే కదా")

        # Honest AI identity answer still works
        t_ai = await _run_turn(scenario_env, query="Are you AI or a real person?", history=hist_rt, call_memory=mem_rt)
        assert "AI assistant" in t_ai["reply"]

    asyncio.run(_run())


def test_32_part2_pooja_voice_config_and_cached_audio_regeneration(monkeypatch: pytest.MonkeyPatch):
    """Verify Kavitha voice config (kavitha_te_conversation, pace=1.0, temp=0.75), Telugu+English only UI/pools (Hindi disabled), and cache regeneration."""
    import base64
    from types import SimpleNamespace
    from app.core.config import settings
    from app.services import sarvam_tts_service as tts_mod
    from app.services import sarvam_stt_service as stt_mod

    assert settings.AGENT_NAME == "Kavitha"
    assert settings.SARVAM_TTS_SPEAKER_TE == "kavitha_te_conversation"
    assert settings.TELEPHONY_TTS_SPEAKER_TE == "kavitha_te_conversation"
    assert settings.SARVAM_TTS_PACE == 1.0
    assert settings.TELEPHONY_TTS_PACE == 1.0
    assert settings.TELEPHONY_TTS_TEMPERATURE == 0.75
    assert settings.SARVAM_TTS_SPEAKER_EN == "ishita_enhi_customer"

    cfg_te = tts_mod.get_unified_voice_config(language="Telugu")
    assert cfg_te.speaker == "kavitha_te_conversation"
    assert cfg_te.pace == 1.0
    assert cfg_te.temperature == 0.75

    # Hindi voice/STT paths disabled -> Hindi routes to simple English (no hi-IN)
    assert stt_mod._resolve_stt_language_code("Hindi", "codemix") != "hi-IN"
    assert tts_mod.SARVAM_TTS_LANGUAGE_CODES["Hindi"] == "en-IN"
    assert orch_mod.resolve_effective_language("Auto", text_sample="मुझे website चाहिए") == "English"

    greet_te = orch_mod.build_initial_greeting(language="Telugu")
    greet_en = orch_mod.build_initial_greeting(language="English")
    assert "Kavitha" in greet_te and "Tarun" not in greet_te
    assert "Kavitha" in greet_en and "Tarun" not in greet_en

    sys_p = orch_mod._build_call_agent_system_prompt(
        route="company_specific",
        lang_instruction="Speak Tenglish.",
        language="Telugu",
        channel="web",
        app_settings=SimpleNamespace(custom_system_prompt="", temperature=0.75, max_tokens=200, human_transfer_enabled=True),
        identity_verified=False,
        honorific="sir",
    )
    assert "You are Kavitha" in sys_p and "Tarun" not in sys_p
    assert "ZERO Hindi words" in sys_p and "RULES:" in sys_p

    viz_text = (Path(__file__).resolve().parents[2] / "src" / "components" / "VoiceVisualizer.jsx").read_text(encoding="utf-8")
    hook_text = (Path(__file__).resolve().parents[2] / "src" / "hooks" / "useVoiceAssistant.js").read_text(encoding="utf-8")
    assert "kavitha_te_conversation: 'Kavitha · Female Telugu'" in viz_text
    assert "Kavitha · MyShopzzy AI" in viz_text
    assert "Telugu: 'kavitha_te_conversation'" in hook_text
    assert "English: 'ishita_enhi_customer'" in hook_text
    assert "CALL_LANGUAGES = ['English', 'Telugu']" in hook_text

    # Cache clearing & regeneration uses kavitha_te_conversation, pace=1.0, temp=0.75 with zero Hindi clips
    tts_mod.clear_pregenerated_greeting_cache()
    captured_calls: List[Dict[str, Any]] = []

    class _MockTts:
        async def convert(self, **kwargs):
            captured_calls.append(dict(kwargs))
            return SimpleNamespace(audios=[base64.b64encode(b"RIFF" + b"\x00" * 36 + b"\x01\x00" * 1000).decode("ascii")])

    class _MockClient:
        def __init__(self, **kwargs):
            self.text_to_speech = _MockTts()

    monkeypatch.setattr(tts_mod, "AsyncSarvamAI", _MockClient)
    monkeypatch.setattr(tts_mod.settings, "SARVAM_API_KEY", "test_key_redacted")
    tts_mod._SARVAM_TTS_CLIENTS.clear()

    async def _warm_check():
        chunks, cfg = await tts_mod.get_or_pregenerate_greeting_wav_chunks(
            greet_te,
            language="Telugu",
            voice_id=settings.SARVAM_TTS_SPEAKER_TE,
        )
        assert chunks and cfg.speaker == "kavitha_te_conversation"
        for rx_txt in tts_mod.get_reaction_pool_texts(language="Telugu"):
            await tts_mod._synth_wav_chunks_cached(rx_txt, validated="Telugu", cfg=cfg, use_ws_stream=False)
        for fl_txt in tts_mod.get_filler_pool_texts(language="Telugu"):
            await tts_mod._synth_wav_chunks_cached(fl_txt, validated="Telugu", cfg=cfg, use_ws_stream=False)

    asyncio.run(_warm_check())
    assert captured_calls
    assert all(c["speaker"] == "kavitha_te_conversation" for c in captured_calls)
    assert all(c["pace"] == 1.0 and c["temperature"] == 0.75 for c in captured_calls)
    tts_mod.clear_pregenerated_greeting_cache()


def test_33_part1_lokesh_live_call_regressions(scenario_env, monkeypatch: pytest.MonkeyPatch):
    """Part 1 regression tests using exact live call failure lines: Ma'am gender, లేదమ్మా website/pitch/orders no-repeat, no WhatsApp ordering, fragments ఆ/మరో & empty interrupted, step_day keeps 5 PM, no double reaction."""
    from types import SimpleNamespace
    from app.api.routes import voice_ws as ws_mod

    # 1. Customer addressing agent as Ma'am / Madam must NEVER make caller 'madam'
    lokesh_cust = SimpleNamespace(name="Lokesh", gender=None, additional_notes=None, enquiry_category="Retail", business_requirements=None, previous_summary=None)
    assert orch_mod.resolve_customer_honorific(customer=lokesh_cust, customer_name="Lokesh", query="Yes Ma'am, Madam మీరు చెప్పండి") == "sir"
    female_cust = SimpleNamespace(name="Sita", gender="female", additional_notes=None, enquiry_category="Retail", business_requirements=None, previous_summary=None)
    assert orch_mod.resolve_customer_honorific(customer=female_cust, customer_name="Sita", query="Hello") == "madam"

    # 2. Telugu negatives 'website ఏమీ లేదమ్మా' + last-3-turn website guard + no repeated pitch
    p_upd = orch_mod._quick_extract_profile_updates("website ఏమీ లేదమ్మా", {"business_type": "Clothing & Apparel"}, awaiting_website=True)
    assert p_upd.get("has_website") == "no"
    assert orch_mod._recent_customer_answered_website([{"role": "customer", "content": "website ఏమీ లేదమ్మా"}]) == "no"

    mem = _new_call_memory()
    mem["no_website_pitched"] = True
    mem["customer_profile"] = {"business_type": "Clothing & Apparel", "has_website": "no", "sales_channels": ["WhatsApp"]}
    filtered_rep = orch_mod._filter_duplicate_or_invalid_reply_sentence(
        "మీకు ఇప్పటికే ఏమైనా website ఉందా sir?",
        profile=mem["customer_profile"],
        call_memory=mem,
        call_state=mem["call_state"],
        history=[{"role": "customer", "content": "website ఏమీ లేదమ్మా"}],
        clean_query="WhatsApp-లో తీసుకుంటున్నాం",
        hon="sir",
    )
    assert filtered_rep is None
    filtered_pitch = orch_mod._filter_duplicate_or_invalid_reply_sentence(
        "MyShopzzy లో మీ clothing shop కి website కొన్ని నిమిషాల్లోనే ready అవుతుంది.",
        profile=mem["customer_profile"],
        call_memory=mem,
        call_state=mem["call_state"],
        history=[],
        clean_query="WhatsApp-లో తీసుకుంటున్నాం",
        hon="sir",
    )
    assert filtered_pitch is None
    filtered_ch = orch_mod._filter_duplicate_or_invalid_reply_sentence(
        "మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు sir?",
        profile=mem["customer_profile"],
        call_memory=mem,
        call_state=mem["call_state"],
        history=[{"role": "customer", "content": "WhatsApp-లో తీసుకుంటున్నాం"}],
        clean_query="ఆ",
        hon="sir",
    )
    assert filtered_ch is None

    # 3. No invented 'WhatsApp ordering' / 'digital billing', and locked honorific never mixes sir + madam
    scrubbed = orch_mod._sanitize_voice_text_rules(
        "MyShopzzy లో WhatsApp ordering ఇంకా digital billing ఉంది madam.",
        honorific="sir",
        language="Telugu",
    )
    assert "whatsapp ordering" not in scrubbed.lower()
    assert "digital billing" not in scrubbed.lower()
    assert "madam" not in scrubbed.lower()

    # 4. 1-word unclear fragments 'ఆ.' / 'మరో.' detected + empty [interrupted] omitted from session memory
    assert orch_mod.is_unclear_single_word_fragment("ఆ.") is True
    assert orch_mod.is_unclear_single_word_fragment("మరో.") is True
    assert orch_mod.is_unclear_single_word_fragment("హా చెప్పండి") is False
    conv_id = uuid.uuid4()
    ws_mod.session_memory.clear(str(conv_id))
    ws_mod.session_memory.append_turn(str(conv_id), role="customer", content="Hello")
    ws_mod.session_memory.append_turn(str(conv_id), role="ai", content="అవును sir.")
    ws_mod._update_interrupted_history_sync(conversation_id=conv_id, ai_msg_id=None, played_text="")
    mem_turns = ws_mod.session_memory.get_history(str(conv_id))
    assert not any("[interrupted]" in str(t.get("content") or "") for t in mem_turns)

    # 5. '5 o'clock-కి చేయండి' followed by unclear 'మరో.' remembers 5 PM and re-asks ONLY the missing day
    mem_b = _new_call_memory()
    mem_b["stage"] = 7
    mem_b["demo_state"] = "step_day"
    mem_b["call_state"]["demo_status"] = "accepted"
    r_time = orch_mod.advance_demo_booking_machine(
        query="5 o'clock-కి చేయండి",
        call_memory=mem_b,
        language="Telugu",
        honorific="sir",
        route="human_transfer",
    )
    assert mem_b["demo_booking"]["time_24h"] == "17:00"
    assert r_time and "ఏ రోజు" in r_time["reply"]
    mem_b["used_sentences"].append("సరే sir, సాయంత్రం ఐదు గంటలకు నోట్ చేసుకున్నాను. ఏ రోజు call చేయమంటారు?")
    r_unclear = orch_mod.advance_demo_booking_machine(
        query="మరో.",
        call_memory=mem_b,
        language="Telugu",
        honorific="sir",
        route="discovery_reply",
    )
    assert r_unclear is not None
    assert mem_b["demo_booking"]["time_24h"] == "17:00"
    assert "ఏ రోజు" in r_unclear["reply"] and "ఏ time అన్నారు" not in r_unclear["reply"]

    # 6. Double-reaction prevention + Hindi/ellipsis cleanup + single-call JSON validation helper
    assert orch_mod.strip_leading_reaction("హా sir. ఓహ్, clothes business ఆ!") == "ఓహ్, clothes business ఆ!"
    s_clean = orch_mod._sanitize_voice_text_rules("అచ్ఛా, అంటే… మీరు… Instagram లో ఉన్నారా ji? <break time='200ms'/>", honorific="sir", language="Telugu")
    assert "అచ్ఛా" not in s_clean and "<break" not in s_clean and s_clean.count("…") <= 1

    async def _run_unified_check():
        mem_u = _new_call_memory()
        prof_u = orch_mod.get_or_init_customer_profile(mem_u)
        facts_res = orch_mod._validate_and_apply_turn_extracted_facts(
            {"business_type": "Clothing Shop", "has_website": "no", "sales_channels": ["WhatsApp"], "has_physical_shop": True},
            prof_u,
            mem_u,
            clean_query="website ఏమీ లేదమ్మా",
        )
        assert facts_res["has_website"] == "no"
        assert prof_u["business_type"] == "Clothing Shop"
        assert "WhatsApp" in prof_u["sales_channels"]

    asyncio.run(_run_unified_check())


def test_34_part2_live_transcript_regression_suite(scenario_env, monkeypatch: pytest.MonkeyPatch):
    """Part 2 live regression suite on the 3 most recent real transcripts (30s/LLM call, 3m/test)."""
    if not IS_LIVE_LLM:
        pytest.skip("Set LIVE_LLM_TESTS=1 to run the full live-LLM transcript regression suite")
    monkeypatch.setattr(orch_mod.settings, "GEMINI_TIMEOUT_SECONDS", 30.0)

    transcript_scenarios = [
        (
            "Scenario A: Vegetable + Offline Shop + Features + Demo Booking",
            [
                "హా చెప్పండి",
                "మేము vegetable business చేస్తున్నామండి",
                "website ఏమీ లేదమ్మా",
                "Orders WhatsApp through తీసుకుంటున్నామండి. Shop కూడా ఉంది.",
                "రోజుకి యాభై orders వస్తాయి",
                "features ఏంటి?",
                "సరే arrange చేయండి",
                "రేపు 5 o'clock-కి చేయండి",
                "Lokesh",
            ],
        ),
        (
            "Scenario B: Lokesh Clothing Live Call (Ma'am gender trap + WhatsApp + Price + Booking)",
            [
                "హా అవునండి ma'am, చెప్పండి",
                "మాది clothing business అండి madam",
                "website ఏమీ లేదమ్మా",
                "WhatsApp లో orders తీసుకుంటున్నాం. Offline shop కూడా ఉంది.",
                "Price ఎంత sir?",
                "సరే arrange చేయండి",
                "రేపు సాయంత్రం 3:30 కి చేయండి",
                "Lokesh",
            ],
        ),
        (
            "Scenario C: Busy -> Mixed Signal -> Plan Difference -> Hindi input -> English reply",
            [
                "ఆ free-యే వద్దు sir, చెప్పండి.",
                "మాది. Clothes business అండి.",
                "లేదండి website లేదు, Instagram లో sell చేస్తాం.",
                "Pro ఇంకా Advance difference ఏంటి?",
                "मुझे थोड़ा doubt है, price ज्यादा लग रहा है।",
                "Okay, what about customers finding orders from my Instagram?",
            ],
        ),
    ]

    all_latencies: List[float] = []
    passed_scenarios = 0
    scenario_results: List[str] = []
    sample_replies: List[Dict[str, Any]] = []

    async def _run_all():
        nonlocal passed_scenarios
        for title, cust_lines in transcript_scenarios:
            mem = _new_call_memory()
            opening = orch_mod.build_initial_greeting(language="Telugu")
            orch_mod.record_call_phrases(opening, mem)
            mem["stage"] = 1
            hist = [{"role": "assistant", "content": opening}]
            turns: List[Dict[str, Any]] = []
            seen_questions: set[str] = set()
            seen_pitch = False
            saw_sir = False
            saw_madam = False
            try:
                had_website_known = False
                had_channels_known = False
                had_phys_explained = False
                had_insta_explained = False
                sales_moment_logs: List[str] = []
                for msg in cust_lines:
                    prev_p = dict(mem.get("customer_profile") or {})
                    prev_hw = str(prev_p.get("has_website") or "").lower()
                    t_res = await asyncio.wait_for(
                        _run_turn(scenario_env, query=msg, history=hist, call_memory=mem),
                        timeout=30.0,
                    )
                    turns.append(t_res)
                    all_latencies.append(float(t_res["latency_ms"]))
                    rep = t_res["reply"]
                    low_r = rep.lower()
                    assert rep.strip(), f"FAIL [empty turn] in {title} on {msg!r}"
                    assert "whatsapp ordering" not in low_r, f"FAIL [invented WhatsApp ordering] {rep}"
                    assert "digital billing" not in low_r, f"FAIL [invented digital billing] {rep}"
                    assert not re.search(r"[\u0900-\u097F]|అచ్ఛా|\bachch?a\b|\bhaan\b", rep, re.I), f"FAIL [Hindi word/script] {rep}"
                    if re.search(r"[\u0900-\u097F]", msg):
                        assert not re.search(r"[\u0C00-\u0C7F]", rep), f"FAIL [Hindi input got Telugu reply] {title} {msg!r}: {rep}"
                        assert t_res.get("language") == "English", f"FAIL [Hindi input language!=English] {t_res}"
                        assert not re.search(r"understand your concern|(?:i'd|i would)\s+be\s+happy\s+to", low_r), f"FAIL [call-centre cliché] {rep}"
                        en_sents = [s for s in re.split(r"(?<=[.!?।])\s+", rep.strip()) if s.strip()]
                        assert len(en_sents) <= 2, f"FAIL [English turn >2 sentences ({len(en_sents)})] {rep}"
                    if "price ज्यादा" in msg.lower():
                        # Deferred Instagram moment must NOT attach to an unrelated price objection
                        assert "instagram" not in low_r, f"FAIL [Deferred Instagram attached to price objection] {rep}"
                    if had_website_known:
                        assert not orch_mod._sentence_asks_website(rep), f"FAIL [re-asked website after known] {title}: {rep}"
                    if had_channels_known:
                        assert not orch_mod._sentence_asks_orders_channel(rep), f"FAIL [re-asked orders channel after known] {title}: {rep}"
                    prof_after = (t_res.get("customer_profile") or {})
                    cur_hw = str(prof_after.get("has_website") or "").lower()
                    fired_no_web_here = False
                    if prev_hw != "no" and cur_hw == "no":
                        fired_no_web_here = True
                        assert any(k in low_r for k in ("నిమిషాల్లో", "minutes", "త్వరగా", "ready", "వెంటనే", "రెడీ")), f"FAIL [no-website turn missed instant-website pitch] {title} {msg!r}: {rep}"
                        assert any(k in low_r for k in ("bank", "నేరుగా", "account", "అకౌంట్")) and any(k in low_r for k in ("commission", "కమిషన్", "వస్తుంది")), f"FAIL [no-website turn missed bank/no-commission] {title} {msg!r}: {rep}"
                        assert "?" in rep, f"FAIL [no-website turn missed follow-up question] {title} {msg!r}: {rep}"
                        rep_sents = [s for s in re.split(r"(?<=[.!?।])\s+", rep.strip()) if s.strip()]
                        assert len(rep_sents) <= 3, f"FAIL [no-website turn >3 sentences ({len(rep_sents)})] {rep}"
                        sales_moment_logs.append(f"MOMENT_NO_WEBSITE | U={msg!r} -> A={rep!r}")
                    if not had_phys_explained and (prof_after.get("has_physical_shop") or any(tok in msg.lower() for tok in ("offline", "shop కూడా"))):
                        if not fired_no_web_here:
                            assert ("bill" in low_r or "బిల్" in rep) and ("stock" in low_r or "స్టాక్" in rep), f"FAIL [offline-shop turn missed billing+stock] {title} {msg!r}: {rep}"
                            had_phys_explained = True
                            sales_moment_logs.append(f"MOMENT_OFFLINE_SHOP | U={msg!r} -> A={rep!r}")
                    elif not had_phys_explained and mem.get("offline_shop_explained"):
                        had_phys_explained = True
                        sales_moment_logs.append(f"MOMENT_OFFLINE_SHOP_DEFERRED | U={msg!r} -> A={rep!r}")
                    if not had_insta_explained and ("instagram" in [str(c).lower() for c in (prof_after.get("sales_channels") or [])] or "instagram" in msg.lower()):
                        if ("instagram" in low_r or "insta" in low_r or "dm" in low_r or "ఇన్‌స్టా" in rep) and ("website" in low_r or "link" in low_r or "direct" in low_r):
                            had_insta_explained = True
                            sales_moment_logs.append(f"MOMENT_INSTAGRAM | U={msg!r} -> A={rep!r}")
                        elif fired_no_web_here:
                            # Deferred cleanly to next turn so this turn stays <= 3 sentences
                            assert mem.get("deferred_sales_moment") == "instagram" or not mem.get("instagram_dm_explained")
                    elif not had_insta_explained and mem.get("instagram_dm_explained"):
                        had_insta_explained = True
                        sales_moment_logs.append(f"MOMENT_INSTAGRAM_DEFERRED | U={msg!r} -> A={rep!r}")
                    if cur_hw in {"yes", "no"}:
                        had_website_known = True
                    if prof_after.get("sales_channels"):
                        had_channels_known = True
                    if re.search(r"\bsir\b", rep, re.I):
                        saw_sir = True
                    if re.search(r"\bmadam\b|\bma'?am\b", rep, re.I):
                        saw_madam = True
                    assert not (saw_sir and saw_madam), f"FAIL [mixed sir & madam in same call] {title}: {rep}"
                    if "కొన్ని నిమిషాల్లోనే ready అవుతుంది" in rep or "ready in a few minutes" in rep.lower():
                        assert not seen_pitch, f"FAIL [repeated website-in-minutes pitch] {title}: {rep}"
                        seen_pitch = True
                    for s in re.split(r"(?<=[.!?।])\s+", rep):
                        sn = re.sub(r"\s+", " ", s.strip().lower())
                        if s.strip().endswith("?") and len(sn.split()) >= 3:
                            assert sn not in seen_questions, f"FAIL [repeated question '{s}'] {title}: {rep}"
                            seen_questions.add(sn)
                    if len(sample_replies) < 5 and len(rep.split()) >= 6 and t_res.get("stage_label") not in {"DEMO_BOOKING", "DEMO_STEP_5_REPEAT_BOOKING"}:
                        sample_replies.append({"user": msg, "reply": rep, "latency_ms": t_res["latency_ms"]})

                _print_transcript(f"PART 2 LIVE ({orch_mod.settings.GEMINI_MODEL}): {title}", opening, turns)
                for sm_l in sales_moment_logs:
                    print(f"  [{sm_l}]")
                passed_scenarios += 1
                scenario_results.append(f"PASS: {title}")
            except Exception as exc:
                _print_transcript(f"PART 2 LIVE PARTIAL/FAIL ({orch_mod.settings.GEMINI_MODEL}): {title} -> {exc}", opening, turns)
                scenario_results.append(f"FAIL: {title} ({exc.__class__.__name__}: {exc})")

    asyncio.run(asyncio.wait_for(_run_all(), timeout=180.0))
    avg_ms = round(sum(all_latencies) / max(1, len(all_latencies)), 1)
    pct = round(100.0 * passed_scenarios / len(transcript_scenarios), 1)
    print(f"\nLIVE_SUITE_SUMMARY model={orch_mod.settings.GEMINI_MODEL} passed={passed_scenarios}/{len(transcript_scenarios)} ({pct}%) turns={len(all_latencies)} avg_reply_ms={avg_ms}")
    for rline in scenario_results:
        print(f"  {rline}")
    for i, sr in enumerate(sample_replies, 1):
        print(f"SAMPLE_{i} ({sr['latency_ms']}ms) U={sr['user']!r} -> A={sr['reply']!r}")
    assert passed_scenarios == len(transcript_scenarios), "; ".join(scenario_results)


def test_35_fragment_wait_1450ms_vs_complete_short_answers():
    """Verify 1450 ms incomplete-fragment hangover applies ONLY to unfinished fragments ('ఆ.', 'మరో.', 'మాది.', 'మేము.'), never complete short answers ('లేదు', 'హా', 'అవును', 'okay', 'చేయండి')."""
    import json
    import subprocess

    hook_path = (Path(__file__).resolve().parents[2] / "src" / "hooks" / "useVoiceAssistant.js").resolve()
    hook_src = hook_path.read_text(encoding="utf-8")
    # Evaluate exact exported VAD constants and isIncompleteUtteranceTranscript directly from source
    start_i = hook_src.index("export const SILENCE_HANGOVER_MS")
    end_i = hook_src.index("const BACKCHANNEL_MIN_SPEECH_MS")
    vad_code = hook_src[start_i:end_i].replace("export ", "")
    node_script = f"""
{vad_code}
const hangoverMs = (text) =>
  isIncompleteUtteranceTranscript(text, 450)
    ? INCOMPLETE_SILENCE_HANGOVER_MS
    : SHORT_SPEECH_HANGOVER_MS;

const fragments = ["ఆ.", "మరో.", "మాది.", "మేము."];
const completes = ["లేదు", "హా", "అవును", "okay", "చేయండి", "లేదు.", "హా.", "అవును.", "okay.", "చేయండి."];

const out = {{
  incompleteMs: INCOMPLETE_SILENCE_HANGOVER_MS,
  shortMs: SHORT_SPEECH_HANGOVER_MS,
  silenceMs: SILENCE_HANGOVER_MS,
  fragments: Object.fromEntries(fragments.map((x) => [x, hangoverMs(x)])),
  completes: Object.fromEntries(completes.map((x) => [x, hangoverMs(x)])),
}};
console.log(JSON.stringify(out));
"""
    res = subprocess.run(
        ["node", "-e", node_script],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    data = json.loads(res.stdout.strip())
    assert data["incompleteMs"] == 1450
    assert data["shortMs"] == 650
    assert "adaptiveHangover = looksIncomplete" in hook_src
    for frag, ms in data["fragments"].items():
        assert ms == 1450, f"Fragment {frag!r} got {ms}ms (expected 1450ms)"
    for comp, ms in data["completes"].items():
        assert ms == 650, f"Complete short answer {comp!r} got {ms}ms (must NOT wait 1450ms)"


def test_36_three_sales_moments_enforced_even_if_llm_skips_them(scenario_env):
    """Verify all 3 mandatory sales moments (no website, offline shop billing+stock, Instagram -> direct website) execute cleanly in-turn via _enforce_mandatory_sales_moments."""
    mem = _new_call_memory()
    prof = orch_mod.get_or_init_customer_profile(mem)
    prof["business_type"] = "Clothing Shop"

    # Moment 1: has_website becomes "no" -> even if LLM only asked a question, reply MUST include instant-website + bank/no-commission + question
    orch_mod._validate_and_apply_turn_extracted_facts(
        {"has_website": "no"},
        prof,
        mem,
        clean_query="website ఏమీ లేదమ్మా",
    )
    m1 = orch_mod._compute_pending_sales_moments(prof, mem, "website ఏమీ లేదమ్మా")
    assert m1["no_website"] is True
    r1 = orch_mod._enforce_mandatory_sales_moments(
        "అవునా, పర్లేదు. మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు?",
        moments=m1,
        profile=prof,
        call_memory=mem,
        hon="sir",
        language="Telugu",
    )
    assert "నిమిషాల్లో" in r1 and "bank account" in r1 and "commission తీసుకోము" in r1 and "?" in r1

    # Moment 2: Offline shop mentioned -> reply MUST explain shop billing + stock in one place
    orch_mod._validate_and_apply_turn_extracted_facts(
        {"sales_channels": ["WhatsApp"], "has_physical_shop": True},
        prof,
        mem,
        clean_query="WhatsApp లో orders తీసుకుంటున్నాం. Offline shop కూడా ఉంది.",
    )
    m2 = orch_mod._compute_pending_sales_moments(prof, mem, "WhatsApp లో orders తీసుకుంటున్నాం. Offline shop కూడా ఉంది.")
    assert m2["offline_shop"] is True
    r2 = orch_mod._enforce_mandatory_sales_moments(
        "అర్థమైంది.",
        moments=m2,
        profile=prof,
        call_memory=mem,
        hon="sir",
        language="Telugu",
    )
    assert "bill generate చేయొచ్చు" in r2 and "stock" in r2.lower() and "ఒకే చోట" in r2

    # Moment 3: No website + Instagram in same turn -> delivers no_website first (<=3 sents) and defers Instagram to next turn
    mem_ig = _new_call_memory()
    prof_ig = orch_mod.get_or_init_customer_profile(mem_ig)
    prof_ig["business_type"] = "Clothing Shop"
    orch_mod._validate_and_apply_turn_extracted_facts(
        {"has_website": "no", "sales_channels": ["Instagram"]},
        prof_ig,
        mem_ig,
        clean_query="లేదండి website లేదు, Instagram లో sell చేస్తాం.",
    )
    m3 = orch_mod._compute_pending_sales_moments(prof_ig, mem_ig, "లేదండి website లేదు, Instagram లో sell చేస్తాం.")
    assert m3["no_website"] is True and m3["instagram"] is False
    assert mem_ig.get("deferred_sales_moment") == "instagram"
    r3 = orch_mod._enforce_mandatory_sales_moments(
        "అలాగా. రోజుకి ఎన్ని orders వస్తుంటాయి?",
        moments=m3,
        profile=prof_ig,
        call_memory=mem_ig,
        hon="sir",
        language="Telugu",
    )
    assert "నిమిషాల్లో" in r3 and "bank account" in r3 and "?" in r3
    assert len([s for s in re.split(r"(?<=[.!?।])\s+", r3.strip()) if s.strip()]) <= 3

    # Next turn delivers deferred Instagram moment in <=3 sents
    m3_next = orch_mod._compute_pending_sales_moments(prof_ig, mem_ig, "రోజుకి పదిహేను orders వస్తాయి")
    assert m3_next["instagram"] is True
    r3_next = orch_mod._enforce_mandatory_sales_moments(
        "సరే అండి, పదిహేను orders అంటే బాగుంది.",
        moments=m3_next,
        profile=prof_ig,
        call_memory=mem_ig,
        hon="sir",
        language="Telugu",
    )
    assert "Instagram" in r3_next and "DMs లో కాకుండా" in r3_next and "website లోనే order చేసి pay" in r3_next
    assert len([s for s in re.split(r"(?<=[.!?।])\s+", r3_next.strip()) if s.strip()]) <= 3

    # End-to-end stream_assistant_response single-JSON-call: delivers highest priority moment per turn (<=3 sents) and defers others to next turns
    async def _run_e2e_stream_sm():
        import json as _js

        async def _fake_json_stream(**_kwargs):
            payload = {
                "extracted_facts": {
                    "name": None,
                    "business_type": "Clothing Shop",
                    "location": None,
                    "has_website": "no",
                    "website_platform": None,
                    "sales_channels": ["Instagram"],
                    "has_physical_shop": True,
                    "main_problem": None,
                    "orders_per_day": None,
                    "product_count": None,
                    "needs_pos": True,
                    "needs_delivery": None,
                    "interest_level": None,
                    "objection": None,
                },
                "customer_question": None,
                "intent": "discovery_reply",
                "reply_text": "అలాగా. రోజుకి ఎన్ని orders వస్తుంటాయి?",
            }
            raw = _js.dumps(payload, ensure_ascii=False)
            for idx in range(0, len(raw), 24):
                yield raw[idx : idx + 24]

        orig_ref = orch_mod._ORIG_STREAM_GEMINI
        orch_mod.stream_gemini_chat = _fake_json_stream
        orch_mod._ORIG_STREAM_GEMINI = _fake_json_stream
        try:
            mem_e2e = _new_call_memory()
            mem_e2e["stage"] = 4
            evs1 = []
            async for ev in orch_mod.stream_assistant_response(
                scenario_env,
                query="లేదండి website లేదు, Instagram లో sell చేస్తాం, offline shop కూడా ఉంది.",
                history=[{"role": "assistant", "content": "మీకు ఇప్పటికే ఏమైనా website ఉందా?"}],
                channel="web",
                language_override="Telugu",
                fallback_language="Telugu",
                call_memory=mem_e2e,
            ):
                evs1.append(ev)
            comp1 = [e for e in evs1 if e.get("event") == "complete"][-1]
            delta1 = "".join(e.get("text") or "" for e in evs1 if e.get("event") == "delta").strip()
            assert delta1 == comp1["text"]
            assert "నిమిషాల్లో" in comp1["text"] and "bank account" in comp1["text"] and "commission తీసుకోము" in comp1["text"]
            assert "?" in comp1["text"]
            assert len([s for s in re.split(r"(?<=[.!?।])\s+", comp1["text"].strip()) if s.strip()]) <= 3

            # Turn 2 delivers deferred Instagram moment
            evs2 = []
            async for ev in orch_mod.stream_assistant_response(
                scenario_env,
                query="రోజుకి ఇరవై orders వస్తాయి",
                history=[
                    {"role": "assistant", "content": comp1["text"]},
                ],
                channel="web",
                language_override="Telugu",
                fallback_language="Telugu",
                call_memory=mem_e2e,
            ):
                evs2.append(ev)
            comp2 = [e for e in evs2 if e.get("event") == "complete"][-1]
            assert "Instagram" in comp2["text"] and "DMs లో కాకుండా" in comp2["text"]
            assert len([s for s in re.split(r"(?<=[.!?।])\s+", comp2["text"].strip()) if s.strip()]) <= 3

            # Turn 3 delivers remaining offline_shop moment on shop management topic fit
            evs3 = []
            async for ev in orch_mod.stream_assistant_response(
                scenario_env,
                query="షాపులో కూడా customers వస్తుంటారు, ఎలా manage చేయాలి?",
                history=[
                    {"role": "assistant", "content": comp2["text"]},
                ],
                channel="web",
                language_override="Telugu",
                fallback_language="Telugu",
                call_memory=mem_e2e,
            ):
                evs3.append(ev)
            comp3 = [e for e in evs3 if e.get("event") == "complete"][-1]
            assert ("bill" in comp3["text"].lower() or "బిల్" in comp3["text"]) and "stock" in comp3["text"].lower()
            assert len([s for s in re.split(r"(?<=[.!?।])\s+", comp3["text"].strip()) if s.strip()]) <= 3
        finally:
            orch_mod.stream_gemini_chat = orig_ref
            orch_mod._ORIG_STREAM_GEMINI = orig_ref

    asyncio.run(_run_e2e_stream_sm())


def test_37_outage_retry_fallback_model_hold_line_callback(scenario_env, monkeypatch: pytest.MonkeyPatch, caplog):
    """Verify fast retries (~300ms), fallback model switch on 503, Pooja outage audio + CRM callback when all fail, and ts logging."""
    import app.services.gemini_service as gem_mod
    import app.api.routes.voice_ws as ws_mod
    from app.models.customer import Customer
    from app.models.conversation import Conversation
    from app.services.sarvam_tts_service import UnifiedVoiceConfig

    assert gem_mod._backoff_seconds(0) == pytest.approx(0.3)
    assert 0.5 <= gem_mod._backoff_seconds(1) <= 0.65
    assert getattr(orch_mod.settings, "FALLBACK_GEMINI_MODEL", "") == "gemini-3.1-flash-lite"

    # 1. Primary 503 -> seamless switch to FALLBACK_GEMINI_MODEL
    called_models: List[str] = []

    async def _primary_503_then_fallback(**kwargs):
        m = kwargs.get("model_override")
        called_models.append(str(m))
        if m == orch_mod.settings.GEMINI_MODEL:
            raise gem_mod.GeminiServiceError(
                code="GEMINI_SERVER_ERROR",
                message="busy",
                status_code=503,
                retryable=True,
                model=m,
                failure_reason="503 UNAVAILABLE",
            )
        yield '{"extracted_facts": {}, "customer_question": null, "intent": "discovery_reply", "reply_text": "హలో, మీ business గురించి చెప్పండి."}'

    orig_stream = orch_mod._ORIG_STREAM_GEMINI
    monkeypatch.setattr(orch_mod, "stream_gemini_chat", _primary_503_then_fallback)
    monkeypatch.setattr(orch_mod, "_ORIG_STREAM_GEMINI", _primary_503_then_fallback)
    monkeypatch.setattr(orch_mod.settings, "GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(orch_mod.settings, "FALLBACK_GEMINI_MODEL", "gemini-3.1-flash-lite")

    async def _run_fallback_switch():
        evs = []
        mem = _new_call_memory()
        mem["stage"] = 3
        async for ev in orch_mod.stream_assistant_response(
            scenario_env,
            query="హలో చెప్పండి",
            history=[{"role": "assistant", "content": "Hello sir, నేను MyShopzzy నుంచి Pooja మాట్లాడుతున్నా."}],
            channel="web",
            language_override="Telugu",
            fallback_language="Telugu",
            call_memory=mem,
        ):
            evs.append(ev)
        comp = [e for e in evs if e.get("event") == "complete"][-1]
        assert comp["model"] == "gemini-3.1-flash-lite"
        assert "business" in comp["text"]

    caplog.set_level("WARNING")
    asyncio.run(_run_fallback_switch())
    assert called_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert any("GEMINI_FALLBACK_MODEL_SWITCH ts=" in r.getMessage() for r in caplog.records)

    # 2. Both primary and fallback fail 503 -> Pooja outage audio + CRM callback saved in PostgreSQL/SQLite
    async def _both_503(**kwargs):
        raise gem_mod.GeminiServiceError(
            code="GEMINI_SERVER_ERROR",
            message="all models busy",
            status_code=503,
            retryable=True,
            model=kwargs.get("model_override"),
            failure_reason="503 UNAVAILABLE",
        )
        yield ""  # pragma: no cover

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", _both_503)
    monkeypatch.setattr(orch_mod, "_ORIG_STREAM_GEMINI", _both_503)

    cust = Customer(
        name="Outage Test Lead",
        phone="+919876500001",
        external_id="IG-OUTAGE-1",
    )
    scenario_env.add(cust)
    scenario_env.commit()
    scenario_env.refresh(cust)
    conv = Conversation(customer_id=cust.id, channel="web_voice", language="Telugu", status="active")
    scenario_env.add(conv)
    scenario_env.commit()
    scenario_env.refresh(conv)

    from sqlalchemy.orm import sessionmaker
    TestSessionLocal = sessionmaker(bind=scenario_env.get_bind(), autocommit=False, autoflush=False)
    monkeypatch.setattr(ws_mod, "SessionLocal", TestSessionLocal)
    monkeypatch.setattr(ws_mod, "get_sarvam_tts_status", lambda: {"ready": True})
    monkeypatch.setattr(ws_mod, "_ORIG_SYNTH_SARVAM", object())

    async def _fake_static_wav(text: str, **_kwargs):
        return [b"RIFFfakewavbytes"], ws_mod.get_unified_voice_config(
            language="Telugu",
            voice_id="kavitha_te_conversation",
            sample_rate=22050,
        )

    monkeypatch.setattr(ws_mod, "get_or_synth_static_reply_wav_chunks", _fake_static_wav)

    sent_frames: List[Dict[str, Any]] = []

    async def _fake_send(frame: Dict[str, Any]) -> None:
        sent_frames.append(frame)

    mem_o = _new_call_memory()
    mem_o["stage"] = 6

    async def _run_outage_ws(txt: str, seq_num: int):
        await ws_mod._execute_streaming_query(
            safe_send=_fake_send,
            conversation_id=conv.id,
            customer_scope_id=cust.id,
            customer_record=cust,
            customer_name=cust.name,
            user_text=txt,
            requested_language="Telugu",
            resolved_language="Telugu",
            detected_code="te-IN",
            active_tts_provider="sarvam",
            active_voice_id="kavitha_te_conversation",
            utterance_id=f"utt-outage-{seq_num}",
            turn_seq=seq_num,
            turn_started_at=0.0,
            is_cancelled=lambda: False,
            call_memory=mem_o,
        )

    caplog.clear()
    # 1st Gemini failure -> asks to repeat, NO callback line, NO session_ended, keeps pending query
    asyncio.run(_run_outage_ws("మా textile business కోసం custom shipping rules ఎలా ఉంటాయి?", 2))
    assert any("VOICE_LLM_OUTAGE ts=" in r.getMessage() for r in caplog.records)
    tts_frames_1 = [f for f in sent_frames if f.get("type") == "tts_audio_chunk"]
    assert tts_frames_1 and tts_frames_1[0]["voice_id"] == "kavitha_te_conversation"
    assert "Sorry sir, ఒకసారి మళ్ళీ చెప్తారా?" in tts_frames_1[0]["text"]
    assert "మళ్ళీ call చేస్తా" not in tts_frames_1[0]["text"]
    assert mem_o.get("pending_customer_query") == "మా textile business కోసం custom shipping rules ఎలా ఉంటాయి?"
    assert not any(f.get("type") == "session_ended" for f in sent_frames)
    scenario_env.refresh(cust)
    assert cust.follow_up_status != "Callback Requested"

    # 2nd consecutive Gemini failure -> callback line, CRM callback saved, and session ended politely
    sent_frames.clear()
    asyncio.run(_run_outage_ws("హలో మళ్ళీ చెప్తున్నా textile business", 3))
    orch_mod._ORIG_STREAM_GEMINI = orig_stream

    tts_frames_2 = [f for f in sent_frames if f.get("type") == "tts_audio_chunk"]
    assert tts_frames_2 and tts_frames_2[0]["voice_id"] == "kavitha_te_conversation"
    assert "network కొంచెం slow గా ఉంది. ఒక్క నిమిషంలో మళ్ళీ call చేస్తా." in tts_frames_2[0]["text"]
    assert not any(f.get("type") == "error" for f in sent_frames)
    assert any(f.get("type") == "session_ended" and f.get("end_call") is True for f in sent_frames)

    scenario_env.refresh(cust)
    assert cust.follow_up_status == "Callback Requested"
    assert cust.call_outcome == "Callback Requested - Technical Delay"


def test_38_no_duplicate_pitch_on_paraphrase_and_3_sentence_cap(scenario_env):
    """Verify _enforce_mandatory_sales_moments adds NOTHING when LLM paraphrased in its own words and enforces <=3 short sentences."""
    # 1. Paraphrased no_website (uses "త్వరగా ready", "account లోకి వస్తుంది", "commission")
    mem1 = _new_call_memory()
    prof1 = orch_mod.get_or_init_customer_profile(mem1)
    prof1["business_type"] = "Clothing Shop"
    prof1["has_website"] = "no"
    para1 = "అలాగా! మీ clothing shop కి website త్వరగా ready అవుతుంది, customers pay చేసే డబ్బు నేరుగా మీ account లోకి వస్తుంది, ఎటువంటి commission ఉండదు. ఇప్పుడు orders ఎలా వస్తున్నాయి?"
    out1 = orch_mod._enforce_mandatory_sales_moments(
        para1,
        moments={"no_website": True, "instagram": False, "offline_shop": False},
        profile=prof1,
        call_memory=mem1,
        hon="sir",
        language="Telugu",
    )
    assert out1 == para1, f"Expected zero duplication on paraphrased no_website, got: {out1}"

    # 2. Paraphrased offline_shop (uses "bill", "stock")
    mem2 = _new_call_memory()
    prof2 = orch_mod.get_or_init_customer_profile(mem2)
    prof2["has_physical_shop"] = True
    para2 = "అర్థమైంది. మీ shop లో వచ్చినవాళ్ళకి ఇదే app లో bill ఇవ్వొచ్చు, మొత్తం stock కూడా ఇక్కడే తెలుస్తుంది."
    out2 = orch_mod._enforce_mandatory_sales_moments(
        para2,
        moments={"no_website": False, "instagram": False, "offline_shop": True},
        profile=prof2,
        call_memory=mem2,
        hon="sir",
        language="Telugu",
    )
    assert out2 == para2, f"Expected zero duplication on paraphrased offline_shop, got: {out2}"

    # 3. Paraphrased instagram (uses "Instagram", "link", "direct")
    mem3 = _new_call_memory()
    prof3 = orch_mod.get_or_init_customer_profile(mem3)
    prof3["sales_channels"] = ["Instagram"]
    para3 = "బాగుంది. మీ Instagram బయోలో website link ఇస్తే వాళ్ళు DM లో అడగకుండా direct గా order చేస్తారు."
    out3 = orch_mod._enforce_mandatory_sales_moments(
        para3,
        moments={"no_website": False, "instagram": True, "offline_shop": False},
        profile=prof3,
        call_memory=mem3,
        hon="sir",
        language="Telugu",
    )
    assert out3 == para3, f"Expected zero duplication on paraphrased instagram, got: {out3}"

    # 4. >3 sentences input + missed moment still caps output to <= 3 sentences
    mem4 = _new_call_memory()
    prof4 = orch_mod.get_or_init_customer_profile(mem4)
    prof4["sales_channels"] = ["Instagram"]
    verbose_llm = "చాలా బాగుంది. మీరు మంచి designs చేస్తున్నారు. చాలా customers వస్తారు కదా. మీకు రోజుకి ఎన్ని orders వస్తాయి?"
    out4 = orch_mod._enforce_mandatory_sales_moments(
        verbose_llm,
        moments={"no_website": False, "instagram": True, "offline_shop": False},
        profile=prof4,
        call_memory=mem4,
        hon="sir",
        language="Telugu",
    )
    sents4 = [s for s in re.split(r"(?<=[.!?।])\s+", out4.strip()) if s.strip()]
    assert len(sents4) <= 3, f"Expected <=3 sentences after enforcement, got {len(sents4)}: {out4}"
    assert "Instagram" in out4 and "DMs లో కాకుండా" in out4


def test_39_reply_text_first_streaming_hindi_to_english_and_deferred_topic_fit(scenario_env, monkeypatch: pytest.MonkeyPatch):
    """Verify: (1) reply_text streams Sentence 1 immediately before extracted_facts, (2) Hindi->English even under Telugu default, (3) deferred topic-fit + 3-turn TTL."""
    # 1. Hindi input -> simple English even when language_override='Telugu'
    lang_res = orch_mod.analyze_multilingual_turn(
        "मुझे थोड़ा doubt है, price ज्यादा लग रहा है।",
        "Telugu",
        detected_code="hi-IN",
        fallback_language="Telugu",
    )
    assert lang_res["response_language"] == "English"
    assert lang_res["code_mix_style"] == "hindi_to_english"

    # 2. Prompt instructs reply_text FIRST & English-only when language='English'
    en_prompt = orch_mod._build_call_agent_system_prompt(
        route="company_specific",
        lang_instruction="Reply in English.",
        language="English",
        channel="web",
        app_settings=orch_mod.SettingsService(scenario_env).get_cached_default(),
        identity_verified=False,
        structured_json_turn=True,
    )
    assert en_prompt.index('"reply_text"') < en_prompt.index('"extracted_facts"')
    assert "ఓహ్, clothes business" not in en_prompt

    # 3. reply_text FIRST streaming emits Sentence 1 BEFORE extracted_facts even arrive, and saves facts before next turn
    events_seen: List[Dict[str, Any]] = []
    facts_were_yielded = False

    async def _reply_first_stream(**_kwargs):
        nonlocal facts_were_yielded
        yield '{"reply_text": "Sure, MyShopzzy Pro is quite affordable. '
        yield 'It removes per-order commission fees.", '
        # Pause before extracted_facts; callers consuming delta must already receive Sentence 1 above!
        facts_were_yielded = True
        yield '"extracted_facts": {"orders_per_day": "30", "interest_level": "high"}, "customer_question": null, "intent": "company_specific"}'

    orig_stream = orch_mod._ORIG_STREAM_GEMINI
    monkeypatch.setattr(orch_mod, "stream_gemini_chat", _reply_first_stream)
    monkeypatch.setattr(orch_mod, "_ORIG_STREAM_GEMINI", _reply_first_stream)

    async def _run_reply_first():
        mem_rf = _new_call_memory()
        mem_rf["stage"] = 6
        first_delta_before_facts = False
        async for ev in orch_mod.stream_assistant_response(
            scenario_env,
            query="मुझे थोड़ा doubt है, price ज्यादा लग रहा है।",
            history=[{"role": "assistant", "content": "Do you have a website already?"}],
            channel="web",
            language_override="Telugu",
            fallback_language="Telugu",
            call_memory=mem_rf,
        ):
            events_seen.append(ev)
            if ev.get("event") == "delta" and not facts_were_yielded:
                first_delta_before_facts = True
        return first_delta_before_facts, mem_rf

    got_early_delta, mem_rf = asyncio.run(_run_reply_first())
    orch_mod._ORIG_STREAM_GEMINI = orig_stream
    assert got_early_delta is True, "Sentence 1 MUST stream to TTS before extracted_facts arrive"
    comp_rf = [e for e in events_seen if e.get("event") == "complete"][-1]
    assert comp_rf["language"] == "English"
    assert mem_rf["customer_profile"].get("orders_per_day") == "30"

    # 4. Deferred moment topic-fit & 3-turn TTL
    mem_def = _new_call_memory()
    prof_def = orch_mod.get_or_init_customer_profile(mem_def)
    prof_def.update({"business_type": "Clothing", "has_website": "no", "sales_channels": ["Instagram"]})
    # Dual trigger -> handles no_website, defers instagram (age=0)
    m0 = orch_mod._compute_pending_sales_moments(prof_def, mem_def, "లేదండి website లేదు, Instagram లో sell చేస్తాం.")
    assert m0["no_website"] is True and m0["instagram"] is False
    mem_def["no_website_pitched"] = True
    assert mem_def.get("deferred_sales_moment") == "instagram"

    # Turn 1 (age=1): Unrelated price objection -> MUST NOT fire Instagram
    mem_def["assistant_turn_count"] = 2
    m_age1 = orch_mod._compute_pending_sales_moments(
        prof_def, mem_def, "price ज्यादा लग रहा है", advance_deferred_age=True
    )
    assert m_age1["instagram"] is False

    # Turn 2 (age=2): Another unrelated comparison -> STILL waits
    mem_def["assistant_turn_count"] = 3
    m_age2 = orch_mod._compute_pending_sales_moments(
        prof_def, mem_def, "Pro ఇంకా Advance difference ఏంటి?", advance_deferred_age=True
    )
    assert m_age2["instagram"] is False

    # Turn 3 (age=3): TTL reached (3 turns elapsed) -> triggers cleanly!
    mem_def["assistant_turn_count"] = 4
    m_age3 = orch_mod._compute_pending_sales_moments(
        prof_def, mem_def, "సరే తర్వాత చూద్దాం", advance_deferred_age=True
    )
    assert m_age3["instagram"] is True

    # Topic-fit turn (orders/customers) triggers IMMEDIATELY even at age=1
    mem_fit = _new_call_memory()
    prof_fit = {"has_website": "no", "sales_channels": ["Instagram"]}
    mem_fit["no_website_pitched"] = True
    mem_fit["deferred_sales_moment"] = "instagram"
    mem_fit["deferred_moment_age"] = 0
    mem_fit["deferred_age_turn_stamp"] = 1
    mem_fit["assistant_turn_count"] = 2
    m_fit = orch_mod._compute_pending_sales_moments(
        prof_fit, mem_fit, "మాకు Instagram ద్వారా orders వస్తాయి", advance_deferred_age=True
    )
    assert m_fit["instagram"] is True


def test_40_barge_debug_disabled_by_default(monkeypatch: pytest.MonkeyPatch):
    """Verify BARGE_DEBUG per-chunk/debug logging is OFF by default and controlled by VOICE_BARGE_DEBUG."""
    import app.api.routes.voice_ws as ws_mod

    monkeypatch.delenv("VOICE_BARGE_DEBUG", raising=False)
    monkeypatch.setattr(ws_mod.settings, "VOICE_BARGE_DEBUG", False)
    assert ws_mod._barge_debug_enabled() is False

    monkeypatch.setenv("VOICE_BARGE_DEBUG", "1")
    assert ws_mod._barge_debug_enabled() is True


def test_41_live_call_speech_end_to_first_audio_latency(scenario_env, monkeypatch: pytest.MonkeyPatch):
    """Measure real customer-speech-end -> first-audio-chunk latency (median & worst) across a live Gemini + Sarvam Bulbul call."""
    if not IS_LIVE_LLM:
        pytest.skip("Set LIVE_LLM_TESTS=1 to measure real speech-end to first-audio latency")
    from dotenv import dotenv_values
    env_path = Path(__file__).resolve().parents[1] / ".env"
    env_sarvam = (dotenv_values(env_path).get("SARVAM_API_KEY") or "").strip() if env_path.exists() else ""
    sarvam_key = (os.getenv("SARVAM_API_KEY") or orch_mod.settings.SARVAM_API_KEY or env_sarvam).strip()
    if not sarvam_key:
        pytest.skip("SARVAM_API_KEY required for real TTS latency check")
    monkeypatch.setattr(orch_mod.settings, "SARVAM_API_KEY", sarvam_key)

    import statistics
    import time
    import app.api.routes.voice_ws as ws_mod
    from app.models.customer import Customer
    from app.models.conversation import Conversation
    from sqlalchemy.orm import sessionmaker

    monkeypatch.setattr(orch_mod.settings, "GEMINI_TIMEOUT_SECONDS", 30.0)
    TestSessionLocal = sessionmaker(bind=scenario_env.get_bind(), autocommit=False, autoflush=False)
    monkeypatch.setattr(ws_mod, "SessionLocal", TestSessionLocal)

    cust = Customer(name="Live Speed Test", phone="+919876500099", external_id="IG-SPEED-1")
    scenario_env.add(cust)
    scenario_env.commit()
    scenario_env.refresh(cust)
    conv = Conversation(customer_id=cust.id, channel="web_voice", language="Telugu", status="active")
    scenario_env.add(conv)
    scenario_env.commit()
    scenario_env.refresh(conv)

    live_turns = [
        "హా చెప్పండి",
        "మాది clothing shop అండి.",
        "website ఏమీ లేదు.",
        "Instagram ద్వారా orders తీసుకుంటాం.",
        "Pro ఇంకా Advance difference ఏంటి?",
        "मुझे थोड़ा doubt है, price ज्यादा लग रहा है।",
    ]
    mem = _new_call_memory()
    opening = orch_mod.build_initial_greeting(language="Telugu")
    orch_mod.record_call_phrases(opening, mem)
    mem["stage"] = 1

    first_audio_latencies: List[float] = []
    turn_logs: List[str] = []

    async def _run_live_ws_call():
        # Warm TLS + 5 no-website cached Pooja audio variants just like FastAPI startup
        from app.services.gemini_service import warm_gemini_llm_and_embeddings

        await warm_gemini_llm_and_embeddings()
        await asyncio.gather(
            *(
                ws_mod.get_or_synth_static_reply_wav_chunks(v, language="Telugu")
                for v in orch_mod.NO_WEBSITE_PITCH_VARIANTS_TE
            )
        )
        for idx, msg in enumerate(live_turns, 1):
            frames: List[Dict[str, Any]] = []

            async def _capture_send(frame: Dict[str, Any]) -> None:
                frames.append(frame)

            t_speech_end = time.perf_counter()
            await ws_mod._execute_streaming_query(
                safe_send=_capture_send,
                conversation_id=conv.id,
                customer_scope_id=cust.id,
                customer_record=cust,
                customer_name=cust.name,
                user_text=msg,
                requested_language="Telugu",
                resolved_language="Telugu",
                detected_code="hi-IN" if re.search(r"[\u0900-\u097F]", msg) else "te-IN",
                active_tts_provider="sarvam",
                active_voice_id="kavitha_te_conversation",
                utterance_id=f"utt-speed-{idx}",
                turn_seq=idx,
                turn_started_at=t_speech_end,
                is_cancelled=lambda: False,
                call_memory=mem,
            )
            audio_frames = [f for f in frames if f.get("type") == "tts_audio_chunk" and not f.get("is_filler")]
            comp_frames = [f for f in frames if f.get("type") in {"ai_response", "ai_response_complete"}]
            assert audio_frames, f"Turn {idx} produced no Sarvam audio chunks: {frames}"
            assert comp_frames, f"Turn {idx} missing ai_response frame: {frames}"
            metrics = comp_frames[0].get("metrics") or {}
            raw_fa = (
                audio_frames[0].get("first_audio_chunk_ms")
                or metrics.get("speech_end_to_first_audio_ms")
                or metrics.get("first_audio_chunk_ms")
                or metrics.get("total_ms")
            )
            fa_ms = float(raw_fa) if raw_fa is not None else round((time.perf_counter() - t_speech_end) * 1000.0, 1)
            if msg == "website ఏమీ లేదు.":
                assert fa_ms < 1000.0, f"Expected cached no-website turn <1000ms, got {fa_ms}ms"
            if re.search(r"[\u0900-\u097F]", msg):
                en_text = str(comp_frames[0].get("text") or "")
                assert comp_frames[0].get("language") == "English"
                assert not re.search(r"[\u0C00-\u0C7F]", en_text), (
                    f"Hindi turn {idx} leaked Telugu text: {en_text!r}"
                )
                assert not re.search(r"understand your concern|(?:i'd|i would)\s+be\s+happy\s+to", en_text.lower()), (
                    f"Hindi->English turn {idx} used call-centre cliché: {en_text!r}"
                )
                en_sents = [s for s in re.split(r"(?<=[.!?।])\s+", en_text.strip()) if s.strip()]
                assert len(en_sents) <= 2, f"English turn {idx} exceeded 2 sentences ({len(en_sents)}): {en_text!r}"
            first_audio_latencies.append(fa_ms)
            turn_logs.append(
                f"Turn {idx}: speech_end_to_first_audio_ms={fa_ms:.1f} total_ms={metrics.get('total_ms')} "
                f"llm_first_token_ms={metrics.get('llm_first_token_ms')} llm_ms={metrics.get('llm_ms')} "
                f"lang={comp_frames[0].get('language')} U={msg!r} -> A={comp_frames[0].get('text')!r}"
            )

    asyncio.run(asyncio.wait_for(_run_live_ws_call(), timeout=180.0))
    med_ms = round(statistics.median(first_audio_latencies), 1)
    worst_ms = round(max(first_audio_latencies), 1)
    print(f"\nLIVE_WS_LATENCY turns={len(first_audio_latencies)} median_first_audio_ms={med_ms} worst_first_audio_ms={worst_ms}")
    for line in turn_logs:
        print(f"  {line}")
    assert len(first_audio_latencies) == len(live_turns)


def test_42_no_website_5_cached_variants_and_crisp_english_no_cliches(scenario_env, monkeypatch: pytest.MonkeyPatch):
    """Verify 5 distinct cached no-website variants (no repeat in call, LLM skipped) and <=2-sentence non-cliché English replies."""
    # 1. Verify 5 variants each cover instant-website, bank account, commission, <=3 sents, and distinct orders questions
    variants = orch_mod.NO_WEBSITE_PITCH_VARIANTS_TE
    assert len(variants) == 5
    tail_questions = set()
    for v in variants:
        assert "నిమిషాల్లోనే" in v and "bank account" in v and "commission" in v
        sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", v.strip()) if s.strip()]
        assert len(sents) <= 3
        assert sents[-1].endswith("?")
        tail_questions.add(sents[-1])
    assert len(tail_questions) == 5, "Each of the 5 variants must end with a different orders question"

    # 2. Pure "website ఏమీ లేదు." hits cached variant without calling Gemini, never repeating in same call
    async def _fail_if_llm_called(**_kwargs):
        raise AssertionError("Gemini LLM must NOT be called for pure 'website ఏమీ లేదు.'")
        yield ""  # pragma: no cover

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", _fail_if_llm_called)
    monkeypatch.setattr(orch_mod, "_ORIG_STREAM_GEMINI", _fail_if_llm_called)

    seen_picked = set()
    for trial in range(5):
        mem = _new_call_memory()
        mem["stage"] = 4
        mem["last_goal_label"] = "GOAL_DISCOVER_WEBSITE"
        mem["used_no_website_variants"] = list(seen_picked)
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Clothing"

        async def _run_pure_no_web():
            evs = []
            async for ev in orch_mod.stream_assistant_response(
                scenario_env,
                query="website ఏమీ లేదు.",
                history=[{"role": "assistant", "content": "మీకు ఇప్పటికే ఏమైనా website ఉందా?"}],
                channel="web",
                language_override="Telugu",
                fallback_language="Telugu",
                call_memory=mem,
            ):
                evs.append(ev)
            return evs

        evs = asyncio.run(_run_pure_no_web())
        comp = [e for e in evs if e.get("event") == "complete"][-1]
        assert comp["mode"] == "gemini_faq_cache"
        assert comp["text"] in variants
        assert comp["text"] not in seen_picked
        seen_picked.add(comp["text"])
        assert mem["customer_profile"]["has_website"] == "no"
    assert len(seen_picked) == 5

    # 3. No-website + extra detail ("Instagram లో sell చేస్తాం") MUST NOT take static shortcut
    mem_extra = _new_call_memory()
    prof_extra = orch_mod.get_or_init_customer_profile(mem_extra)
    assert orch_mod._maybe_pick_cached_no_website_variant(
        profile_obj=prof_extra,
        prev_has_website=None,
        call_memory=mem_extra,
        clean_query="లేదండి website లేదు, Instagram లో sell చేస్తాం.",
        prev_last_q="మీకు ఇప్పటికే ఏమైనా website ఉందా?",
        effective_language="Telugu",
        route="discovery_reply",
        early_return_question=None,
        stage_call_ended=False,
    ) is None

    # 4. Call-centre clichés stripped and English replies capped to <=2 short sentences
    cleaned = orch_mod._strip_english_call_centre_cliches(
        "I completely understand your concern about the price, but Pro is just one thousand nine hundred ninety-nine rupees a year. I'd be happy to show a demo!"
    )
    assert "understand your concern" not in cleaned.lower()
    assert "happy to" not in cleaned.lower()
    assert cleaned.startswith("Fair point.")
    assert "one thousand nine hundred ninety-nine rupees" in cleaned

    en_prompt = orch_mod._build_call_agent_system_prompt(
        route="company_specific",
        lang_instruction="Reply in English.",
        language="English",
        channel="web",
        app_settings=orch_mod.SettingsService(scenario_env).get_cached_default(),
        identity_verified=False,
        response_mode="explain",
        structured_json_turn=True,
    )
    assert "MAX 2 short sentences" in en_prompt
    assert "I completely understand your concern" in en_prompt
    assert "Fair point, sir." in en_prompt


def test_43_real_spawn_voice_turn_and_exception_outage_recovery(tmp_path, monkeypatch, caplog):
    """Exercise the real /ws/voice -> _spawn_voice_or_text_turn pipeline for audio_end, text bypass, unhandled exception recovery, and deadline guard."""
    import base64
    import io
    import logging
    import struct
    import wave

    from app.api.routes import voice_ws as voice_ws_mod
    from app.core.database import get_db
    from app.main import app
    from app.models.customer import Customer
    from app.services import sarvam_tts_service as tts_mod
    from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials

    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant_t43"))
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "test-key")

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=engine, class_=Session
    )

    def _override_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    monkeypatch.setattr(voice_ws_mod, "SessionLocal", TestingSessionLocal)

    async def _fake_stt(audio_bytes, **_kwargs):
        return {
            "text": "మేము clothing business చేస్తున్నాం sir.",
            "raw_transcript": "మేము clothing business చేస్తున్నాం sir.",
            "language": "Telugu",
            "detected_language": "te-IN",
            "language_probability": 1.0,
            "duration_seconds": 1.2,
            "processing_seconds": 0.03,
            "stt_ms": 30.0,
            "request_config": {"model": "saaras:v3", "mode": "codemix"},
            "ambiguous_entity": None,
        }

    monkeypatch.setattr(voice_ws_mod, "transcribe_sarvam_audio", _fake_stt)
    monkeypatch.setattr(
        voice_ws_mod,
        "get_sarvam_tts_status",
        lambda **_kwargs: {
            "ready": True,
            "model": "bulbul:v4-flash",
            "speaker": "kavitha_te_conversation",
            "active_voice_id": "kavitha_te_conversation",
        },
    )

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<" + "h" * 1600, *([1500] * 1600)))
    fake_wav = buf.getvalue()

    async def _fake_synth_tts(text, **_kwargs):
        return tts_mod.SarvamTtsResult(
            audio_bytes=fake_wav,
            media_type="audio/wav",
            provider="sarvam",
            voice_id="kavitha_te_conversation",
            sample_rate=16000,
            latency_ms=12.0,
        )

    async def _fake_static_chunks(text, **_kwargs):
        cfg = tts_mod.get_unified_voice_config(language="Telugu", voice_id="kavitha_te_conversation")
        return [fake_wav], cfg

    monkeypatch.setattr(voice_ws_mod, "synthesize_sarvam_tts", _fake_synth_tts)
    monkeypatch.setattr(voice_ws_mod, "get_or_synth_static_reply_wav_chunks", _fake_static_chunks)
    monkeypatch.setattr(tts_mod, "synthesize_sarvam_tts", _fake_synth_tts)

    async def _fake_gemini_stream(*_args, **_kwargs):
        yield "ఓ, clothing shop ఆ sir! మీకు ఇప్పటికే ఏమైనా website ఉందా sir?"

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", _fake_gemini_stream)

    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)

    pcm_bytes = struct.pack("<" + "h" * 3200, *([2000] * 3200))

    try:
        with AuthenticatedTestClient(app, admin_token) as client:
            # 1. Real live voice path: audio_end -> _spawn_voice_or_text_turn -> streaming reply
            with client.websocket_connect("/ws/voice?language=Telugu&tts_provider=sarvam&stream=1&auto_greet=0") as ws:
                started = ws.receive_json()
                assert started["type"] == "session_started"
                conv_id = uuid.UUID(started["conversation_id"])

                ws.send_json({"type": "audio_start", "language": "Telugu"})
                ws.send_bytes(pcm_bytes)
                ws.send_json(
                    {
                        "type": "audio_end",
                        "mime_type": "audio/pcm",
                        "sample_rate": 16000,
                        "utterance_id": "utt-real-voice-1",
                    }
                )

                frames = []
                for _ in range(25):
                    f = ws.receive_json()
                    frames.append(f)
                    if f.get("type") in {"tts_stream_end", "ai_response_complete", "error"}:
                        break

                types = [f.get("type") for f in frames]
                assert "transcription" in types
                assert "ai_text_delta" in types
                assert "tts_audio_chunk" in types
                assert "ai_response" in types
                complete = [f for f in frames if f.get("type") == "ai_response"][-1]
                assert "clothing" in complete["text"].lower() or "website" in complete["text"].lower()

                # Also verify user_message text-bypass path inside _spawn_voice_or_text_turn
                ws.send_json(
                    {
                        "type": "user_message",
                        "text": "లేదండి, website లేదు sir.",
                        "language": "Telugu",
                        "utterance_id": "utt-real-text-2",
                    }
                )
                t_frames = []
                for _ in range(25):
                    f = ws.receive_json()
                    t_frames.append(f)
                    if f.get("type") in {"tts_stream_end", "ai_response_complete", "error"}:
                        break
                t_types = [f.get("type") for f in t_frames]
                assert "ai_response" in t_types

            # 2. Force an unhandled exception inside _spawn_voice_or_text_turn and verify outage recovery
            async def _boom_streaming_query(**_kwargs):
                raise RuntimeError("simulated crash inside turn")

            monkeypatch.setattr(voice_ws_mod, "_execute_streaming_query", _boom_streaming_query)
            caplog.clear()
            with caplog.at_level(logging.ERROR, logger="myshopzzy.voice_ws"):
                with client.websocket_connect("/ws/voice?language=Telugu&tts_provider=sarvam&stream=1&auto_greet=0") as ws:
                    started2 = ws.receive_json()
                    conv_id2 = uuid.UUID(started2["conversation_id"])
                    cust_id2 = uuid.UUID(started2["customer_id"])

                    ws.send_json({"type": "audio_start", "language": "Telugu"})
                    ws.send_bytes(pcm_bytes)
                    ws.send_json(
                        {
                            "type": "audio_end",
                            "mime_type": "audio/pcm",
                            "sample_rate": 16000,
                            "utterance_id": "utt-crash-1",
                        }
                    )

                    crash_frames = []
                    for _ in range(20):
                        f = ws.receive_json()
                        crash_frames.append(f)
                        if f.get("type") in {"ai_response_complete", "error"}:
                            break

                    c_types = [f.get("type") for f in crash_frames]
                    assert "ai_text_delta" in c_types
                    assert "tts_audio_chunk" in c_types
                    assert "ai_response_complete" in c_types
                    crash_complete = [f for f in crash_frames if f.get("type") == "ai_response_complete"][-1]
                    assert crash_complete.get("outage_fallback") is True
                    assert "Sorry sir, ఒకసారి మళ్ళీ చెప్తారా?" in crash_complete["text"]

                    assert any("VOICE_SPAWN_TURN_CRASH" in rec.message for rec in caplog.records)

                    check_db = TestingSessionLocal()
                    try:
                        cust_row = check_db.query(Customer).filter(Customer.id == cust_id2).first()
                        assert cust_row is not None
                        assert cust_row.follow_up_status != "Callback Requested"
                    finally:
                        check_db.close()

                    # 2nd consecutive crash -> saves callback & emits session_ended politely
                    ws.send_json(
                        {
                            "type": "user_message",
                            "text": "హలో మళ్ళీ చెప్పా",
                            "language": "Telugu",
                            "utterance_id": "utt-crash-2",
                        }
                    )
                    crash2_frames = []
                    for _ in range(20):
                        f = ws.receive_json()
                        crash2_frames.append(f)
                        if f.get("type") in {"session_ended", "error"}:
                            break
                    crash2_complete = [f for f in crash2_frames if f.get("type") == "ai_response_complete"][-1]
                    assert "మళ్ళీ call చేస్తా" in crash2_complete["text"]
                    assert any(f.get("type") == "session_ended" and f.get("end_call") is True for f in crash2_frames)

                    check_db = TestingSessionLocal()
                    try:
                        cust_row = check_db.query(Customer).filter(Customer.id == cust_id2).first()
                        assert cust_row is not None
                        assert cust_row.follow_up_status == "Callback Requested"
                    finally:
                        check_db.close()

            # 3. Hung turn must leave "Understanding..." via deadline watchdog and emit outage line
            monkeypatch.setenv("VOICE_TURN_DEADLINE_SECONDS", "0.15")

            async def _hang_streaming_query(**_kwargs):
                await asyncio.sleep(5.0)
                return "Telugu"

            monkeypatch.setattr(voice_ws_mod, "_execute_streaming_query", _hang_streaming_query)
            with client.websocket_connect("/ws/voice?language=Telugu&tts_provider=sarvam&stream=1&auto_greet=0") as ws:
                _ = ws.receive_json()
                ws.send_json(
                    {
                        "type": "user_message",
                        "text": "Hello sir",
                        "language": "Telugu",
                        "utterance_id": "utt-hang-1",
                    }
                )
                hang_frames = []
                for _ in range(20):
                    f = ws.receive_json()
                    hang_frames.append(f)
                    if f.get("type") in {"ai_response_complete", "error"}:
                        break
                hang_complete = [f for f in hang_frames if f.get("type") == "ai_response_complete"][-1]
                assert hang_complete.get("outage_fallback") is True
                assert "Sorry sir, ఒకసారి మళ్ళీ చెప్తారా?" in hang_complete["text"]
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        qdrant_module.reset_qdrant_client_cache()


def test_44_tts_disk_cache_on_demand_stt_audit_and_no_hindi_cache(tmp_path, monkeypatch):
    """Verify TTS cache persists to disk across memory clears, STT audit stays disabled unless flagged, and no Hindi clips remain."""
    import io
    import struct
    import wave

    from app.services import sarvam_tts_service as tts_mod

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("ENABLE_TTS_STT_AUDIT", raising=False)
    monkeypatch.setattr(tts_mod, "_TTS_DISK_CACHE_DIR", tmp_path)
    tts_mod._PREGENERATED_GREETING_CACHE.clear()

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<" + "h" * 800, *([500] * 800)))
    dummy_wav = buf.getvalue()

    synth_calls = {"n": 0}

    async def _fake_synth(text, **_kwargs):
        synth_calls["n"] += 1
        return tts_mod.SarvamTtsResult(
            audio_bytes=dummy_wav,
            media_type="audio/wav",
            provider="sarvam",
            voice_id="kavitha_te_conversation",
            sample_rate=16000,
            latency_ms=5.0,
        )

    monkeypatch.setattr(tts_mod, "synthesize_sarvam_tts", _fake_synth)

    try:
        chunks1, _cfg1 = asyncio.run(
            tts_mod.get_or_synth_static_reply_wav_chunks(
                "Hello sir, MyShopzzy నుంచి Kavitha మాట్లాడుతున్నా.",
                language="Telugu",
                voice_id="kavitha_te_conversation",
            )
        )
        assert synth_calls["n"] == 1
        assert len(list(tmp_path.glob("*.wav"))) == 1
        assert chunks1

        # Simulate restart by wiping in-memory cache; disk cache must serve without re-synthesizing
        tts_mod._PREGENERATED_GREETING_CACHE.clear()
        chunks2, _cfg2 = asyncio.run(
            tts_mod.get_or_synth_static_reply_wav_chunks(
                "Hello sir, MyShopzzy నుంచి Kavitha మాట్లాడుతున్నా.",
                language="Telugu",
                voice_id="kavitha_te_conversation",
            )
        )
        assert synth_calls["n"] == 1
        assert chunks2 == chunks1

        # Changing text or voice settings must trigger a fresh synthesis and write a new cache file
        asyncio.run(
            tts_mod.get_or_synth_static_reply_wav_chunks(
                "సరే sir, మా team call చేస్తారు.",
                language="Telugu",
                voice_id="kavitha_te_conversation",
            )
        )
        assert synth_calls["n"] == 2
        assert len(list(tmp_path.glob("*.wav"))) == 2
    finally:
        tts_mod._PREGENERATED_GREETING_CACHE.clear()

    # STT audit must be a no-op when ENABLE_TTS_STT_AUDIT is not set
    audit_calls = {"n": 0}

    async def _fail_if_audit_runs(*_args, **_kwargs):
        audit_calls["n"] += 1

    monkeypatch.setattr(tts_mod, "verify_tts_clip_with_stt", _fail_if_audit_runs)
    assert tts_mod.schedule_tts_stt_audit(b"123", "test", source="unit") is None
    assert audit_calls["n"] == 0

    # No Hindi reactions / backchannels / warmups anywhere
    hi_backchannels = tts_mod.get_backchannel_pool_texts(language="Hindi")
    assert hi_backchannels
    assert not any(re.search(r"[\u0900-\u097F]", txt) for txt in hi_backchannels)
    hi_react = tts_mod.pick_context_reaction(user_text="ठीक है", language="Hindi")
    assert not re.search(r"[\u0900-\u097F]", hi_react)

    main_src = (BACKEND_DIR / "app" / "main.py").read_text(encoding="utf-8")
    assert 'language="Hindi"' not in main_src
    assert '"Hindi"' not in main_src


def test_45_time_regression_and_bare_hours_across_ist_times(scenario_env, monkeypatch: pytest.MonkeyPatch):
    """Verify bare hours map into DEMO_HOURS (5->17:00, 11->11:00, 3->15:00), 'madam' never triggers 'am', and 8 AM / 2 PM / 6 PM behave accurately."""
    for hh in (8, 14, 18):
        now_ist = datetime(2026, 12, 17, hh, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
        today_d = now_ist.date()

        # Bare hours without am/pm must map into DEMO_HOURS (10:00-19:00)
        res_11 = orch_mod.resolve_demo_time_ist("11", target_date=today_d + orch_mod.timedelta(days=1), now_ist=now_ist)
        assert res_11["status"] == "valid" and res_11["time_24h"] == "11:00"
        res_3 = orch_mod.resolve_demo_time_ist("3", target_date=today_d + orch_mod.timedelta(days=1), now_ist=now_ist)
        assert res_3["status"] == "valid" and res_3["time_24h"] == "15:00"
        res_5 = orch_mod.resolve_demo_time_ist("5", target_date=today_d + orch_mod.timedelta(days=1), now_ist=now_ist)
        assert res_5["status"] == "valid" and res_5["time_24h"] == "17:00"

        for phrase in ("ఈరోజు 5 o'clock", "5 o'clock madam ఈరోజు", "evening 5 o'clock-కి"):
            if "ఈరోజు" in phrase:
                r_day = orch_mod.resolve_demo_day_ist(phrase, now_ist=now_ist)
                assert r_day["status"] == "valid" and r_day["date"] == today_d
            r_time = orch_mod.resolve_demo_time_ist(phrase, target_date=today_d, now_ist=now_ist)
            if hh < 17:
                assert r_time["status"] == "valid", f"Expected valid at {hh}:00 for {phrase!r}, got {r_time}"
                assert r_time["time_24h"] == "17:00"
            else:
                assert r_time["status"] == "past_today", f"Expected past_today at {hh}:00 for {phrase!r}, got {r_time}"
                assert "morning 10" not in (r_time.get("nearest_prompt") or "")

    async def _run():
        # Full turn at 8 AM IST when demo was offered -> "ఈరోజు 5 o'clock చేయండి" must NOT re-ask time and NEVER treat 5 as 5 AM
        ist_8am = datetime(2026, 12, 17, 8, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
        monkeypatch.setattr(orch_mod, "_get_ist_now", lambda now_ist=None: now_ist or ist_8am)

        mem = _new_call_memory()
        mem["stage"] = 7
        mem["demo_state"] = "offered"
        mem["demo_offered"] = True
        mem["call_state"]["demo_status"] = "offered"
        t_8am = await _run_turn(scenario_env, query="ఈరోజు 5 o'clock చేయండి", history=[], call_memory=mem)
        _assert_all_fail_rules([t_8am])
        assert mem["demo_booking"].get("time_24h") == "17:00"
        assert t_8am["stage_label"] == "DEMO_STEP_ASK_NAME"
        assert "morning 10" not in t_8am["reply"]
        assert "ఏ time" not in t_8am["reply"] and "ఎన్ని గంటలకు" not in t_8am["reply"]

        # Also test "5 o'clock madam ఈరోజు" from offered state at 8 AM
        mem_m = _new_call_memory()
        mem_m["stage"] = 7
        mem_m["demo_state"] = "offered"
        mem_m["demo_offered"] = True
        mem_m["call_state"]["demo_status"] = "offered"
        t_madam = await _run_turn(scenario_env, query="5 o'clock madam ఈరోజు", history=[], call_memory=mem_m)
        _assert_all_fail_rules([t_madam])
        assert mem_m["demo_booking"].get("time_24h") == "17:00"
        assert t_madam["stage_label"] == "DEMO_STEP_ASK_NAME"

    asyncio.run(_run())


def test_46_advance_price_line_and_no_double_reaction_or_double_sir(scenario_env, monkeypatch: pytest.MonkeyPatch):
    """Verify updated Advance price wording and code enforcement of <=1 reaction and <=1 'sir' per reply."""
    price_te = orch_mod._match_cached_voice_faq(
        query="Pro plan price ఎంత sir?",
        language="Telugu",
        honorific="sir",
        kb_ready=True,
        call_memory=_new_call_memory(),
    )
    assert price_te is not None
    assert "పెద్దదైతే" not in price_te
    assert "వేరే దేశాలకి కూడా అమ్మాలంటే Advance two thousand nine hundred ninety-nine." in price_te

    price_en = orch_mod._match_cached_voice_faq(
        query="What is the plan price?",
        language="English",
        honorific="sir",
        kb_ready=True,
        call_memory=_new_call_memory(),
    )
    assert price_en is not None
    assert "larger business" not in price_en.lower()
    assert "sell internationally" in price_en.lower()

    collapsed = orch_mod.collapse_double_reactions_and_honorifics("అవును sir. అర్థమైంది sir.", max_honorifics=1)
    assert collapsed == "అవును sir."
    assert len(re.findall(r"\bsir\b", collapsed, re.IGNORECASE)) <= 1

    collapsed2 = orch_mod.collapse_double_reactions_and_honorifics(
        "అవును sir. అర్థమైంది sir. మీ shop కి website ready అవుతుంది sir.",
        max_honorifics=1,
    )
    assert "అర్థమైంది" not in collapsed2
    assert len(re.findall(r"\bsir\b", collapsed2, re.IGNORECASE)) <= 1

    async def _run():
        async def _double_rx_llm(**_kwargs):
            yield "అవును sir. అర్థమైంది sir. మీ clothing shop కి website రెడీ అవుతుంది sir."

        monkeypatch.setattr(orch_mod, "stream_gemini_chat", _double_rx_llm)
        mem = _new_call_memory()
        mem["stage"] = 6
        mem["step5_pitched"] = True
        mem["no_website_pitched"] = True
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Clothing & Apparel"
        prof["has_website"] = "yes"
        prof["website_platform"] = "Shopify"
        prof["sales_channels"] = ["Website"]
        prof["orders_per_day"] = "25"
        t = await _run_turn(scenario_env, query="అవునండి చాలా కష్టం అవుతోంది", history=[], call_memory=mem)
        assert len(re.findall(r"\bsir\b", t["reply"], re.IGNORECASE)) <= 1
        assert not ("అవును" in t["reply"] and "అర్థమైంది" in t["reply"])

    asyncio.run(_run())


def test_47_multichannel_acknowledgement_and_honest_ai_unchanged(scenario_env):
    """Verify multi-channel replies acknowledge channels briefly then focus on main sales point, and AI identity stays honest."""
    async def _run():
        mem = _new_call_memory()
        mem["stage"] = 4
        prof = orch_mod.get_or_init_customer_profile(mem)
        prof["business_type"] = "Clothing & Apparel"
        prof["has_website"] = "yes"
        prof["has_physical_shop"] = True
        prof["sales_channels"] = ["Website", "Physical Shop", "WhatsApp"]
        t_mc = await _run_turn(
            scenario_env,
            query="మాకు already website ఉంది, offline shop కూడా ఉంది, WhatsApp లో కూడా orders తీసుకుంటాము",
            history=[],
            call_memory=mem,
        )
        _assert_all_fail_rules([t_mc])
        r_low = t_mc["reply"].lower()
        assert "website" in r_low and "offline shop" in r_low and "whatsapp" in r_low
        assert "ఒకే చోట" in t_mc["reply"] or "app లో" in t_mc["reply"]
        assert len(re.findall(r"\bsir\b", t_mc["reply"], re.IGNORECASE)) <= 1

        # Honest AI identity rule preserved
        intent_ai = orch_mod.classify_conversation_intent("Are you a real person or an AI?")
        assert intent_ai["route"] == "ai_identity"

    asyncio.run(_run())


def test_48_office_background_ambience_service_config_and_endpoint():
    """Verify subtle office ambience WAV generation, -25..-30 dB mix accuracy, config defaults, API endpoint, and 3-line samples."""
    import math
    import wave

    import numpy as np
    from fastapi.testclient import TestClient

    from app.core.config import settings
    from app.main import app
    from app.services import ambience_service as amb_mod

    assert settings.AMBIENCE_ENABLED is True
    assert float(settings.AMBIENCE_VOLUME_DB) == pytest.approx(-20.0)
    assert "CC0" in amb_mod.AMBIENCE_LICENSE
    assert amb_mod.AMBIENCE_SOURCE

    amb_path = amb_mod.ensure_office_ambience_wav()
    assert amb_path.is_file()
    amb_samples, amb_sr = amb_mod._read_wav_pcm16_mono(amb_path.read_bytes())
    dur_s = len(amb_samples) / float(amb_sr)
    assert 30.0 <= dur_s <= 60.0
    # Seamless loop check (1-sample step across end->start boundary)
    assert abs(float(amb_samples[0] - amb_samples[-1])) < 0.05

    # Generate synthetic 2-second speech WAV and verify mixing level is -25 to -30 dB below speech RMS
    sr = 22050
    t = np.arange(sr * 2, dtype=np.float64) / sr
    speech = 0.22 * np.sin(2.0 * math.pi * 220.0 * t)
    import io

    dry_buf = io.BytesIO()
    with wave.open(dry_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(np.round(speech * 32767.0), -32768, 32767).astype("<i2").tobytes())
    dry_wav = dry_buf.getvalue()

    assert amb_mod.mix_office_ambience_into_wav(dry_wav, enabled=False) == dry_wav
    wet_wav = amb_mod.mix_office_ambience_into_wav(dry_wav, enabled=True, volume_db=-27.0)
    dry_s, _ = amb_mod._read_wav_pcm16_mono(dry_wav)
    wet_s, _ = amb_mod._read_wav_pcm16_mono(wet_wav)
    sp_rms = amb_mod.measure_active_speech_rms(dry_s)
    noise_rms = float(np.sqrt(np.mean(np.square(wet_s - dry_s))))
    rel_db = 20.0 * math.log10(noise_rms / sp_rms)
    assert -30.0 <= rel_db <= -25.0

    # Verify HTTP endpoint + /api/v1/voice/status metadata (without requiring DB session)
    client = TestClient(app)
    r_wav = client.get("/api/v1/voice/ambience.wav")
    assert r_wav.status_code == 200
    assert r_wav.headers["content-type"].startswith("audio/wav")
    assert r_wav.content[:4] == b"RIFF"

    # Verify two comparison recordings of 3 Pooja lines exist and match -25..-30 dB
    sample_dry = BACKEND_DIR / "voice_test" / "ambience" / "sample_without_ambience.wav"
    sample_wet = BACKEND_DIR / "voice_test" / "ambience" / "sample_with_ambience.wav"
    assert sample_dry.is_file() and sample_wet.is_file()
    sd, _ = amb_mod._read_wav_pcm16_mono(sample_dry.read_bytes())
    sw, _ = amb_mod._read_wav_pcm16_mono(sample_wet.read_bytes())
    s_rel_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(np.square(sw - sd)))) / amb_mod.measure_active_speech_rms(sd)
    )
    assert -30.0 <= s_rel_db <= -25.0


def test_44_pending_customer_query_carryover_and_failure_reset(scenario_env):
    """Verify pending_customer_query from 1st outage turn is carried into next turn and answered once recovered."""
    mem = _new_call_memory()
    mem["stage"] = 3
    mem["gemini_consecutive_failures"] = 1
    mem["pending_customer_query"] = "మేము silk sarees business చేస్తున్నామండి"

    ctx = asyncio.run(
        orch_mod._prepare_turn_context(
            scenario_env,
            query="హలో",
            history=[],
            channel="web",
            language_override="Telugu",
            fallback_language="Telugu",
            call_memory=mem,
        )
    )
    assert "silk sarees business" in ctx["clean_query"].lower()
    assert "pending_customer_query" not in mem


def test_45_continuous_ambience_frontend_backend_and_log():
    """Verify continuous -20 dB ambience config, start log string, and zero barge-in/reply stopAmbience calls."""
    root = Path(__file__).resolve().parents[2]
    hook_txt = (root / "src" / "hooks" / "useVoiceAssistant.js").read_text(encoding="utf-8")
    adapter_txt = (root / "src" / "services" / "ttsAdapter.js").read_text(encoding="utf-8")
    ws_txt = (root / "backend" / "app" / "api" / "routes" / "voice_ws.py").read_text(encoding="utf-8")

    # Continuous ambience must NOT stop on barge_in, speakResponse, or interruptSpeech
    assert hook_txt.count("stopAmbience?.()") <= 5
    barge_block = hook_txt.split("const unsubBargeIn = voiceWsClient.on('barge_in'")[1].split("const unsubTtsFallback")[0]
    assert "stopAmbience" not in barge_block
    assert "ambience on, file=${url}, volume=${clampedDb}dB" in adapter_txt
    assert 'logger.info(\n                "ambience on, file=%s, volume=%.1fdB"' in ws_txt


def test_46_one_filler_per_turn_and_parallel_gemini_fallback(monkeypatch: pytest.MonkeyPatch):
    """Verify _hold_line_watchdog never fires if filler_used is set, and stream_gemini_chat races FALLBACK_GEMINI_MODEL after threshold."""
    from types import SimpleNamespace
    import app.services.gemini_service as gem_mod

    ws_src = (Path(__file__).resolve().parents[1] / "app" / "api" / "routes" / "voice_ws.py").read_text(encoding="utf-8")
    hold_block = ws_src.split("async def _hold_line_watchdog()")[1].split("if use_server_sarvam and not effective_clone_id")[0]
    assert 'tts_stats["filler_used"]' in hold_block
    filler_block = ws_src.split("async def _filler_watchdog()")[1].split("async def _hold_line_watchdog()")[0]
    assert 'tts_stats["hold_committed"]' in filler_block
    assert "async with audio_send_lock:" in filler_block

    # Parallel fallback race: slow primary (> threshold), fast fallback -> fallback wins
    started_models: List[str] = []

    class _RaceModels:
        async def generate_content_stream(self, **kwargs):
            m = kwargs.get("model")
            started_models.append(str(m))
            if m == "gemini-slow-primary":
                await asyncio.sleep(0.35)

                async def _slow():
                    yield SimpleNamespace(text="slow primary reply")

                return _slow()

            await asyncio.sleep(0.02)

            async def _fast():
                yield SimpleNamespace(text="fast parallel fallback reply")

            return _fast()

    monkeypatch.setattr(gem_mod.settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        gem_mod.genai,
        "Client",
        lambda **_kw: SimpleNamespace(aio=SimpleNamespace(models=_RaceModels())),
    )
    gem_mod._CLIENT_CACHE.clear()

    async def _run_race():
        out = []
        async for d in gem_mod.stream_gemini_chat(
            system_prompt="s",
            context_text="",
            history=[],
            query="hi",
            model_override="gemini-slow-primary",
            parallel_fallback_model="gemini-fast-fallback",
            parallel_fallback_seconds=0.05,
        ):
            out.append(d)
        return "".join(out)

    res_text = asyncio.run(_run_race())
    assert "fast parallel fallback reply" == res_text
    assert started_models == ["gemini-slow-primary", "gemini-fast-fallback"]
    assert 'tts_stats["aux_spoken"]' in hold_block and 'tts_stats["aux_spoken"]' in filler_block
    assert "is_aux_frame" in ws_src

    # Verify overall_first_token_timeout_seconds aborts promptly when both primary and fallback hang
    class _BothHangModels:
        async def generate_content_stream(self, **_kwargs):
            await asyncio.sleep(5.0)
            async def _never():
                yield SimpleNamespace(text="never")
            return _never()

    monkeypatch.setattr(
        gem_mod.genai,
        "Client",
        lambda **_kw: SimpleNamespace(aio=SimpleNamespace(models=_BothHangModels())),
    )
    gem_mod._CLIENT_CACHE.clear()

    async def _run_hang_deadline():
        async for _ in gem_mod.stream_gemini_chat(
            system_prompt="s",
            context_text="",
            history=[],
            query="hi",
            model_override="gemini-slow-primary",
            parallel_fallback_model="gemini-fast-fallback",
            parallel_fallback_seconds=0.05,
            overall_first_token_timeout_seconds=0.15,
        ):
            pass

    with pytest.raises(gem_mod.GeminiServiceError) as dl_exc:
        asyncio.run(_run_hang_deadline())
    assert dl_exc.value.code == "GEMINI_TIMEOUT"
    assert dl_exc.value.failure_reason == "first_token_deadline"


