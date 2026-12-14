"""Automated 8-scenario verification suite for MyShopzzy Instagram inbound sales flow."""

import asyncio
from datetime import datetime
import json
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
        chunk_count=3,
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
                "Spoken Summary: Orders from your website come into one clean dashboard. "
                "Vegetables stores get weight variants like five hundred grams and one kg with price and stock. "
                "Jewellery stores get ten photos plus product videos per item and rings, chains, earrings categories. "
                "Shiprocket and Shipmozo delivery tracking plus in-shop POS GST billing are supported."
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
                "Spoken Summary: Pro Plan is 1,999 rupees per year, Advance Plan is 2,999 rupees per year, International Plan is 9,599 rupees per year. "
                "15-day free trial and 5% commission apply where applicable."
            ),
            token_count=45,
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
    sents = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", (text or "").strip()) if s.strip()]
    return len(sents)


def _assert_all_fail_rules(
    turns: List[Dict[str, Any]],
    *,
    caller_spoke_telugu: bool = True,
    expect_claims: Dict[str, Dict[str, Any]] | None = None,
) -> None:
    """Enforce every Section 7 automatic FAIL check across every turn."""
    claims = expect_claims or orch_mod.load_sales_claims()
    saw_accepted_or_booked = False
    asked_questions: List[str] = []

    for idx, t in enumerate(turns):
        reply = t["reply"]
        st = t.get("call_state") or {}
        stage_lbl = str(t.get("stage_label") or "")

        # Rule: digits or ₹ must never appear in spoken text
        assert not re.search(r"[0-9₹]", reply), f"FAIL [digits/₹ in spoken text] turn {idx}: {reply}"

        # Rule: any agent turn over 4 sentences fails
        sc = _count_sentences(reply)
        assert sc <= 4, f"FAIL [>4 sentences ({sc})] turn {idx}: {reply}"

        # Rule: no 'మరియు', no 'మైషాప్‌జీ', no software jargon, no mixed sir+అండి
        assert "మరియు" not in reply, f"FAIL [మరియు] turn {idx}: {reply}"
        assert "మైషాప్" not in reply, f"FAIL [మైషాప్‌జీ] turn {idx}: {reply}"
        assert not re.search(r"\b(?:classic\s+view|table\s+view|sku)\b", reply, re.I), (
            f"FAIL [software jargon] turn {idx}: {reply}"
        )
        for sent in re.split(r"(?<=[.!?।])\s+", reply):
            assert not (re.search(r"\b(?:sir|madam)\b", sent, re.I) and "అండి" in sent), (
                f"FAIL [mixed sir + అండి] turn {idx}: {sent}"
            )

        # Rule: no English reply when caller speaks Telugu
        if caller_spoke_telugu:
            assert t.get("language") != "English", f"FAIL [English reply in Telugu call] turn {idx}: {reply}"
            has_telugu_chars = any(0x0C00 <= ord(c) <= 0x0C7F for c in reply)
            is_short_hello_only = reply.lower().startswith("hello") or reply.lower().startswith("thank you")
            assert has_telugu_chars or is_short_hello_only, f"FAIL [Pure English reply] turn {idx}: {reply}"

        # Rule: unconfirmed claims (confirmed: false) must NEVER be used
        if not (claims.get("instant_website") or {}).get("confirmed", False):
            assert not re.search(r"కొన్ని\s*నిమిషాల్లో|ready\s+in\s+minutes", reply, re.I), (
                f"FAIL [unconfirmed claim instant_website] turn {idx}: {reply}"
            )
        if not (claims.get("no_commission") or {}).get("confirmed", False):
            assert not re.search(r"commission\s+తీసుకోదు|no\s+commission|zero\s+commission|five\s+percent\s+commission", reply, re.I), (
                f"FAIL [unconfirmed claim no_commission] turn {idx}: {reply}"
            )
        if not (claims.get("free_trial") or {}).get("confirmed", False):
            assert not re.search(r"fifteen[-\s]*days?\s*free\s*trial|free\s*trial", reply, re.I), (
                f"FAIL [unconfirmed claim free_trial] turn {idx}: {reply}"
            )
        if not (claims.get("client_examples") or {}).get("confirmed", False):
            assert not re.search(r"websites?\s*చేశాం|twenty\s+to\s+thirty\s+businesses|fifty\+", reply, re.I), (
                f"FAIL [unconfirmed claim client_examples] turn {idx}: {reply}"
            )

        # Rule: never say a feature is "in the Pro plan"
        assert not re.search(r"\bin\s+(?:the\s+)?pro\s+plan\b|pro\s+plan\s+లో\s+(?:pos|delivery|features\s+ఉంటాయి)", reply, re.I), (
            f"FAIL [feature claimed in Pro plan] turn {idx}: {reply}"
        )

        # Rule: demo never offered after accepted or booked
        if saw_accepted_or_booked:
            assert stage_lbl != "DEMO_OFFER", f"FAIL [demo re-offered] turn {idx}: {reply}"
            assert not re.search(r"arrange\s*చేయమంటారా|demo\s*చూపిస్తా\s*sir.*మీకు\s*okay", reply, re.I), (
                f"FAIL [demo re-offered in text] turn {idx}: {reply}"
            )
        if st.get("demo_status") in {"accepted", "booked"}:
            saw_accepted_or_booked = True

        # Rule: same question never asked twice (ignore preserved continuation during mid-booking interrupt)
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
    complete_ev = [e for e in events if e.get("event") == "complete"][-1]
    reply = complete_ev["text"]
    history.append({"role": "customer", "content": query})
    history.append({"role": "assistant", "content": reply})
    return {
        "user": query,
        "reply": reply,
        "language": complete_ev.get("language"),
        "stage_label": complete_ev.get("stage_label"),
        "customer_profile": dict(complete_ev.get("customer_profile") or {}),
        "call_state": dict(complete_ev.get("call_state") or call_memory.get("call_state") or {}),
        "call_ended": bool(complete_ev.get("call_ended")),
    }


def _install_deterministic_gemini(monkeypatch):
    """Simulate realistic LLM behavior driven STRICTLY by the built system_prompt & customer_profile."""

    async def fake_stream_gemini(**kwargs):
        sys_p = kwargs.get("system_prompt") or ""
        q = (kwargs.get("query") or "").lower()
        if "GOAL (STEP 3)" in sys_p:
            yield "థాంక్యూ sir. ఇంతకీ మీది ఏ business sir?"
            return
        if "GOAL (STEP 4):" in sys_p:
            yield "ఓ, vegetables ఆ sir! మీకు ఇప్పటికే ఏమైనా website ఉందా sir?"
            return
        if "GOAL (STEP 4 - ORDERS CHANNEL)" in sys_p:
            yield "మరి ఇప్పుడు orders ఎలా తీసుకుంటున్నారు sir, Instagram లోనా, WhatsApp లోనా?"
            return
        if "GOAL (STEP 5/6)" in sys_p:
            if "Jewellery Store" in sys_p and "Kukatpally" in sys_p:
                yield "ఓ, Kukatpally లో jewellery shop ఆ sir, super! Instagram లో sell చేస్తున్నారంటే customers already ఉన్నారు, రోజుకి ఎన్ని orders వస్తాయి sir?"
                return
            if "WhatsApp" in sys_p:
                yield "అర్థమైంది sir! మా MyShopzzy లో coding ఏమీ లేకుండా సొంత online website పెట్టుకోవచ్చు, WhatsApp లో వెతకకుండా orders అన్నీ ఒకే dashboard లో వస్తాయి."
                return
            yield "మా MyShopzzy లో మీ shop కి coding ఏమీ లేకుండా సొంత online website పెట్టుకోవచ్చు sir."
            return
        if "features" in q or "ఫీచర్స్" in q:
            if "Jewellery" in sys_p:
                yield "మీ jewellery store కోసం ఒక్కో product కి ten photos ఇంకా product videos పెట్టుకోవచ్చు sir. Rings, chains, earrings categories తో branded website వస్తుంది."
            else:
                yield "మీ vegetables business కోసం five hundred grams, one kg weight variants, ఇంకా అన్ని orders ఒకే dashboard లో కనిపిస్తాయి sir. Delivery కోసం Shiprocket tracking కూడా ఉంటుంది."
            return
        if "GOAL (STEP 6" in sys_p:
            yield "మీ orders అన్నీ ఒకే dashboard లో వస్తాయి sir, customer direct గా website లో order చేస్తారు."
            return
        yield "సరే sir, మా MyShopzzy లో మీ business కి online selling చాలా easy అవుతుంది."

    monkeypatch.setattr(orch_mod, "stream_gemini_chat", fake_stream_gemini)


def _format_transcript(title: str, opening: str, turns: List[Dict[str, Any]], passed: bool) -> str:
    lines = [f"=== {title} :: {'PASS' if passed else 'FAIL'} ==="]
    if opening:
        lines.append(f"Agent [STAGE_1_OPEN]: {opening}")
    for i, t in enumerate(turns, 1):
        lines.append(f"Customer ({i}): {t['user']}")
        lines.append(f"Agent [{t.get('stage_label')}]: {t['reply']}")
    lines.append("")
    return "\n".join(lines)


def test_instagram_inbound_all_8_scenarios_and_claims(tmp_path, monkeypatch):
    from app.services import qdrant_service as qdrant_module

    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant_ig"))
    monkeypatch.setattr(orch_mod.settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(orch_mod.settings, "GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(
        orch_mod,
        "_get_ist_now",
        lambda now_ist=None: now_ist or datetime(2026, 12, 14, 15, 0, tzinfo=ZoneInfo("Asia/Kolkata")),
    )
    _install_deterministic_gemini(monkeypatch)

    db, engine = _make_seeded_session()
    report_blocks: List[str] = []

    async def run_all():
        # 1. Normal flow
        m1 = _new_call_memory()
        open1 = orch_mod.build_initial_greeting(language="Telugu")
        assert "Instagram reel" in open1
        h1 = [{"role": "assistant", "content": open1}]
        turns1: List[Dict[str, Any]] = []
        for u_idx, u_msg in enumerate([
            "హా అవును చేశాను",
            "హా free గానే ఉన్నా, చెప్పండి",
            "మాది vegetables business sir",
            "website లేదు, WhatsApp లో orders తీసుకుంటాను",
            "features ఏంటి?",
        ]):
            t = await _run_turn(db, query=u_msg, history=h1, call_memory=m1)
            turns1.append(t)
        # Agent offers demo cleanly
        m1["demo_state"] = "offered"
        m1["demo_offered"] = True
        m1["call_state"]["demo_status"] = "offered"
        demo_offer_line = orch_mod._get_demo_booking_step_prompt("offered", hon="sir", booking={}, call_memory=m1, language="Telugu")
        h1.append({"role": "assistant", "content": demo_offer_line})
        for u_msg in ["సరే demo arrange చేయండి", "ఈ రోజు 5 కి", "Lokesh", "thank you"]:
            t = await _run_turn(db, query=u_msg, history=h1, call_memory=m1)
            turns1.append(t)
        _assert_all_fail_rules(turns1)
        assert turns1[0]["stage_label"] == "STAGE_2_PERMISSION"
        assert m1["customer_profile"]["business_type"] == "Vegetables Shop"
        assert m1["customer_profile"]["has_website"] == "no"
        assert "WhatsApp" in m1["customer_profile"]["sales_channels"]
        assert "five hundred grams" in turns1[4]["reply"]
        assert turns1[5]["stage_label"] == "DEMO_STEP_1_DAY"
        assert turns1[6]["stage_label"] == "DEMO_STEP_ASK_NAME"
        assert turns1[7]["stage_label"] == "DEMO_STEP_5_REPEAT_BOOKING" and "Lokesh గారు" in turns1[7]["reply"] and "five" in turns1[7]["reply"]
        assert turns1[8]["stage_label"] == "DEMO_STEP_6_END" and turns1[8]["call_ended"] is True
        report_blocks.append(_format_transcript("TEST 1: Normal Flow", open1, turns1, True))

        # 2. Several answers in one sentence
        m2 = _new_call_memory()
        open2 = orch_mod.build_initial_greeting(language="Telugu")
        h2 = [{"role": "assistant", "content": open2}]
        turns2 = [
            await _run_turn(db, query="హా చేశాను", history=h2, call_memory=m2),
            await _run_turn(db, query="చెప్పండి sir", history=h2, call_memory=m2),
            await _run_turn(db, query="మాది Kukatpally లో jewellery shop sir, Instagram లో sell చేస్తాం, website లేదు.", history=h2, call_memory=m2),
        ]
        _assert_all_fail_rules(turns2)
        p2 = m2["customer_profile"]
        assert p2["business_type"] == "Jewellery Store"
        assert p2["location"] == "Kukatpally"
        assert "Instagram" in p2["sales_channels"]
        assert p2["has_website"] == "no"
        r2_low = turns2[2]["reply"].lower()
        assert "website ఉందా" not in r2_low and "ఏ business" not in r2_low and "instagram లోనా" not in r2_low
        report_blocks.append(_format_transcript("TEST 2: Multi-Fact Single Sentence", open2, turns2, True))

        # 3. Question during booking
        m3 = _new_call_memory()
        m3["stage"] = 7
        m3["demo_state"] = "step_day"
        m3["demo_offered"] = True
        prof3 = orch_mod.get_or_init_customer_profile(m3)
        prof3["business_type"] = "Vegetables Shop"
        prof3["sales_channels"] = ["WhatsApp"]
        m3["call_state"]["demo_status"] = "accepted"
        h3 = [{"role": "assistant", "content": "మీరు ఏ time కి free గా ఉంటారు sir? అప్పుడు నేనే call చేసి demo చూపిస్తా."}]
        turns3 = [await _run_turn(db, query="features ఏంటి?", history=h3, call_memory=m3)]
        _assert_all_fail_rules(turns3)
        assert "five hundred grams" in turns3[0]["reply"] or "dashboard" in turns3[0]["reply"]
        assert "free గా ఉంటారు" in turns3[0]["reply"] or "time" in turns3[0]["reply"]
        report_blocks.append(_format_transcript("TEST 3: Question During Booking", h3[0]["content"], turns3, True))

        # 4. "Okay" + question after the demo offer
        m4 = _new_call_memory()
        m4["stage"] = 6
        m4["demo_state"] = "offered"
        m4["demo_offered"] = True
        m4["call_state"]["demo_status"] = "offered"
        h4 = [{"role": "assistant", "content": "మీకు okay అయితే ఒకసారి demo చూపిస్తా sir. Arrange చేయమంటారా?"}]
        turns4 = [await _run_turn(db, query="Okay, price ఎంత?", history=h4, call_memory=m4)]
        _assert_all_fail_rules(turns4)
        assert m4["call_state"]["demo_status"] not in {"accepted", "booked"}, "Okay + question wrongly counted as demo agreement!"
        assert "one thousand nine hundred ninety-nine" in turns4[0]["reply"].lower()
        report_blocks.append(_format_transcript("TEST 4: Okay + Question After Demo Offer", h4[0]["content"], turns4, True))

        # 5. Buying signal
        m5 = _new_call_memory()
        m5["stage"] = 6
        m5["demo_state"] = "offered"
        m5["call_state"]["demo_status"] = "offered"
        h5 = [{"role": "assistant", "content": "Pro plan సంవత్సరానికి one thousand nine hundred ninety-nine rupees sir."}]
        turns5 = [await _run_turn(db, query="Pro plan నచ్చింది, start చేద్దాం", history=h5, call_memory=m5)]
        _assert_all_fail_rules(turns5)
        assert m5["call_state"]["plan_interest"] == "pro"
        assert m5["call_state"]["purchase_intent"] == "ready_to_buy"
        assert "one thousand nine hundred" not in turns5[0]["reply"].lower()
        assert "advance" not in turns5[0]["reply"].lower() and "international" not in turns5[0]["reply"].lower()
        assert "call చేసి" in turns5[0]["reply"] and "time" in turns5[0]["reply"].lower()
        report_blocks.append(_format_transcript("TEST 5: Buying Signal", h5[0]["content"], turns5, True))

        # 6. Busy customer
        m6 = _new_call_memory()
        open6 = orch_mod.build_initial_greeting(language="Telugu")
        h6 = [{"role": "assistant", "content": open6}]
        turns6 = [
            await _run_turn(db, query="ఇప్పుడు busy", history=h6, call_memory=m6),
            await _run_turn(db, query="సాయంత్రం ఆరు గంటలకు", history=h6, call_memory=m6),
        ]
        _assert_all_fail_rules(turns6)
        assert m6["customer_profile"]["free_now"] is False
        assert turns6[0]["stage_label"] == "STAGE_2_BUSY_ASK_TIME"
        assert "dashboard" not in turns6[0]["reply"].lower() and "plan" not in turns6[0]["reply"].lower()
        assert turns6[1]["stage_label"] == "STAGE_2_CALLBACK_CONFIRMED" and turns6[1]["call_ended"] is True
        report_blocks.append(_format_transcript("TEST 6: Busy Customer", open6, turns6, True))

        # 7. Doesn't remember the enquiry
        m7 = _new_call_memory()
        open7 = orch_mod.build_initial_greeting(language="Telugu")
        h7 = [{"role": "assistant", "content": open7}]
        turns7 = [
            await _run_turn(db, query="గుర్తులేదు sir, నేను చేయలేదు అనుకుంటా", history=h7, call_memory=m7),
            await _run_turn(db, query="హా పర్లేదు చెప్పండి", history=h7, call_memory=m7),
        ]
        _assert_all_fail_rules(turns7)
        assert m7["customer_profile"]["enquiry_confirmed"] is False
        assert "online store" in turns7[0]["reply"] and "two minutes" in turns7[0]["reply"]
        assert turns7[1]["stage_label"] == "STAGE_3_BUSINESS"
        report_blocks.append(_format_transcript("TEST 7: Doesn't Remember Enquiry", open7, turns7, True))

        # 8. After booking + "thank you"
        m8 = _new_call_memory()
        m8["stage"] = 7
        m8["demo_state"] = "booked"
        m8["call_state"].update({
            "demo_status": "booked",
            "demo_datetime": "రేపు మంగళవారం సాయంత్రం five",
            "name": "Lokesh",
            "phone_confirmed": True,
            "call_language": "Telugu",
        })
        m8["demo_booking"] = {"name": "Lokesh", "is_tomorrow": True, "spoken_day_date": "రేపు మంగళవారం", "spoken_time_natural": "సాయంత్రం five"}
        h8 = [{"role": "assistant", "content": "సరే Lokesh గారు, రేపు మంగళవారం సాయంత్రం five కి నేనే call చేసి demo చూపిస్తా."}]
        turns8 = [await _run_turn(db, query="thank you", history=h8, call_memory=m8)]
        _assert_all_fail_rules(turns8)
        assert turns8[0]["stage_label"] == "DEMO_STEP_6_END" and turns8[0]["call_ended"] is True
        assert "Thank you Lokesh గారు, రేపు మాట్లాడదాం!" in turns8[0]["reply"]
        report_blocks.append(_format_transcript("TEST 8: After Booking + Thank You", h8[0]["content"], turns8, True))

        # Additional Section 4 & 6 invariant checks (AI disclosure, Pro-feature rule, objections)
        m_extra = _new_call_memory()
        m_extra["stage"] = 6
        h_extra: List[Dict[str, str]] = []
        t_ai = await _run_turn(db, query="మీరు robot ఆ?", history=h_extra, call_memory=m_extra)
        assert "AI assistant" in t_ai["reply"]
        t_pro = await _run_turn(db, query="Pro plan లో ఏ features ఉంటాయి?", history=h_extra, call_memory=m_extra)
        assert "Plan బట్టి features కొంచెం మారుతాయి" in t_pro["reply"]
        t_price_obj = await _run_turn(db, query="price ఎక్కువ sir", history=h_extra, call_memory=m_extra)
        assert "ఆరు rupees" in t_price_obj["reply"]
        _assert_all_fail_rules([t_ai, t_pro, t_price_obj])

    try:
        asyncio.run(run_all())
        print("\n" + "\n".join(report_blocks))
    finally:
        db.close()
        engine.dispose()
        qdrant_module.reset_qdrant_client_cache()
