"""Tests for structured MyShopzzy KB generation, chunking, retrieval accuracy, and discovery prompting."""

import asyncio
import sys
import uuid
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.core.database import Base  # noqa: E402
from app.models.document_chunk import DocumentChunk  # noqa: E402
from app.models.knowledge_document import KnowledgeDocument  # noqa: E402
from app.services.myshopzzy_kb_builder import (  # noqa: E402
    DEFAULT_SOURCE_DOCX,
    build_structured_myshopzzy_kb_docx,
)
from app.services.rag_service import (  # noqa: E402
    chunk_structured_segments,
    extract_structured_segments,
    rank_chunks_bm25,
)
from app.services import voice_orchestrator as orch_mod  # noqa: E402


def test_structured_kb_builder_preserves_all_authoritative_facts(tmp_path):
    out_docx = build_structured_myshopzzy_kb_docx(
        source_path=DEFAULT_SOURCE_DOCX,
        output_path=tmp_path / "MyShopzzy_Structured_Voice_KB.docx",
    )
    assert out_docx.exists()

    segs = extract_structured_segments(out_docx, "DOCX")
    assert len(segs) == 21

    chunks = chunk_structured_segments(segs)
    assert len(chunks) >= 21

    all_text = "\n".join(text for _p, text in segs)
    for required_fact in (
        "₹1,999",
        "₹2,999",
        "₹9,599",
        "15-day free trial",
        "25 product listings",
        "5% commission",
        "Shiprocket",
        "Shipmozo",
        "https://www.myshopzzy.com/",
        "shopzzysupport@heits.in",
        "7396298533",
        "Up to 10 images per product",
        "Maximum 15 main categories",
        "Maximum 15 subcategories",
    ):
        assert required_fact in all_text

    for _page, seg_text in segs:
        assert seg_text.startswith("KB_TOPIC:")
        assert "Spoken Summary:" in seg_text
        assert "Complete Reference Details:" in seg_text
        # Ensure zero legacy HEITS company text leaked outside the official support email
        cleaned_lower = seg_text.lower().replace("shopzzysupport@heits.in", "")
        assert "heits" not in cleaned_lower


def test_structured_kb_pricing_and_product_retrieval_accuracy(tmp_path):
    out_docx = build_structured_myshopzzy_kb_docx(
        source_path=DEFAULT_SOURCE_DOCX,
        output_path=tmp_path / "MyShopzzy_Structured_Voice_KB.docx",
    )
    segs = extract_structured_segments(out_docx, "DOCX")
    chunk_pairs = chunk_structured_segments(segs)

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_connection, _conn_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)
    db = SessionLocal()
    try:
        doc = KnowledgeDocument(
            id=uuid.uuid4(),
            name="MyShopzzy_Structured_Voice_KB.docx",
            document_title="MyShopzzy Authoritative Voice Knowledge Base",
            file_type="DOCX",
            file_size_bytes=out_docx.stat().st_size,
            processing_status="indexed",
            chunk_count=len(chunk_pairs),
        )
        db.add(doc)
        db.flush()

        rows = []
        for idx, (page_num, content) in enumerate(chunk_pairs):
            ch = DocumentChunk(
                id=uuid.uuid4(),
                document_id=doc.id,
                chunk_index=idx,
                page_number=page_num,
                content=content,
                token_count=len(content.split()),
            )
            db.add(ch)
            rows.append((ch, doc))
        db.commit()

        expected_queries = [
            ("What is the Pro plan price?", "Topic ID: pricing_pro_plan", "1,999"),
            ("How much does the Advance plan cost per year?", "Topic ID: pricing_advance_plan", "2,999"),
            (
                "What is the International plan price and multi-currency USD option?",
                "Topic ID: pricing_international_plan",
                "9,599",
            ),
            (
                "Compare Pro Plan, Advance Plan, and International Plan pricing",
                "Topic ID: pricing_all_plans",
                "1,999",
            ),
            (
                "Is there a 15-day free trial, 5% commission, GST or custom domain?",
                "Topic ID: pricing_trial_gst_domain_charges",
                "15-day free trial",
            ),
            (
                "Can I use POS point of sale billing in my physical shop with UPI?",
                "Topic ID: feature_pos_offline_billing",
                "Point of Sale",
            ),
            (
                "Does MyShopzzy support Shiprocket and Shipmozo shipping tracking?",
                "Topic ID: feature_orders_shipping",
                "Shiprocket",
            ),
            (
                "How many images per product, sizes, weights, SKU, barcode and MOQ?",
                "Topic ID: feature_product_variants_sku",
                "SKU",
            ),
            (
                "How many main categories and subcategories and bulk Excel product upload?",
                "Topic ID: feature_categories_bulk_upload",
                "Excel",
            ),
            (
                "Can I track abandoned orders and download customer data?",
                "Topic ID: feature_crm_abandoned_visitors",
                "Abandoned",
            ),
            (
                "Can I monitor monthly sales, expenses, and restrict employee access to accounts?",
                "Topic ID: feature_accounts_employees",
                "Accounts",
            ),
            (
                "I already sell on Instagram and do not know coding",
                "Topic ID: objections_channels_setup_price",
                "Instagram",
            ),
            (
                "Is there any guarantee of sales or can I talk to a human agent?",
                "Topic ID: objections_demo_sales_commission_human",
                "guarantee",
            ),
            (
                "What is MyShopzzy official website URL, support email and phone number?",
                "Topic ID: contact_official",
                "7396298533",
            ),
        ]

        for query, expected_topic, expected_fact in expected_queries:
            hits = rank_chunks_bm25(query, rows, top_k=3)
            assert hits, f"No chunks matched for query: {query}"
            combined_top3 = "\n".join(h["content"] for h in hits)
            assert expected_topic in combined_top3, f"Expected {expected_topic} in top 3 for: {query}"
            assert expected_fact in combined_top3, f"Expected {expected_fact} in top 3 for: {query}"
            assert hits[0]["content"].startswith("KB_TOPIC:")
            assert "Spoken Summary:" in hits[0]["content"]
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_consultative_discovery_state_and_prompt_guidance(tmp_path, monkeypatch):
    from app.services import qdrant_service as qdrant_module

    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant_disc"))

    # Turn 1: Minimal context -> asks naturally for missing business type
    s1 = orch_mod._analyze_sales_discovery_state([], "What pricing plans do you have?")
    assert s1["known"]["business_type"] is False
    assert "business type" in s1["missing_labels"][0]
    assert s1["discovery_complete"] is False

    # Turn 2: Business + Instagram channel known, still missing existing website & challenge
    history2 = [
        {"role": "user", "content": "I run a jewellery brand and sell on Instagram right now."}
    ]
    s2 = orch_mod._analyze_sales_discovery_state(history2, "How can MyShopzzy help me?")
    assert s2["known"]["business_type"] is True
    assert s2["known"]["selling_channels"] is True
    assert s2["known"]["existing_website"] is False
    assert "website" in s2["missing_labels"][0]
    assert "Pro Plan" in s2["plan_hint"]

    # Turn 2b: Customer confirms having a website without naming the platform -> asks platform next
    history2_site = history2 + [{"role": "user", "content": "Yes, I already have a website."}]
    s2_site = orch_mod._analyze_sales_discovery_state(history2_site, "How does MyShopzzy compare?")
    assert s2_site["known"]["website_platform"] is False
    assert "platform" in s2_site["missing_labels"][0]

    # Turn 3: Website platform + POS challenge known -> Advance/Pro hint & conversion readiness
    history3 = history2 + [
        {
            "role": "user",
            "content": "No website yet, and I also have a physical shop and struggle managing inventory and POS billing.",
        }
    ]
    s3 = orch_mod._analyze_sales_discovery_state(history3, "Which plan should I pick?")
    assert s3["known"]["business_type"] is True
    assert s3["known"]["selling_channels"] is True
    assert s3["known"]["existing_website"] is True
    assert s3["known"]["website_platform"] is True
    assert s3["known"]["challenges"] is True
    assert s3["discovery_complete"] is True
    assert "Advance" in s3["plan_hint"]

    # Tarun Tenglish step-1 greetings, website enquiry opening, honorifics, & special routes
    assert "Tarun" in orch_mod.GREETING_TEXTS["English"]
    assert "Tarun" in orch_mod.GREETING_TEXTS["Telugu"]
    assert "MyShopzzy" in orch_mod.GREETING_TEXTS["Telugu"]
    assert "నమస్కారం అండి" not in orch_mod.GREETING_TEXTS["Telugu"]
    expected_stage1 = "Hello sir, నేను MyShopzzy నుంచి Tarun మాట్లాడుతున్నా."
    assert orch_mod.build_initial_greeting(language="Telugu", customer_name="Ravi Kumar") == expected_stage1
    assert orch_mod.build_initial_greeting(language="Telugu", customer_name="Web Visitor") == expected_stage1
    assert orch_mod.build_initial_greeting(language="Telugu", customer_name="Website Visitor") == expected_stage1
    assert orch_mod.build_initial_greeting(language="Telugu", customer_name="Web Voice Visitor") == expected_stage1
    assert (
        orch_mod.build_initial_greeting(language="Telugu", customer_name="Sunitha", customer_gender="female")
        == "Hello madam, నేను MyShopzzy నుంచి Tarun మాట్లాడుతున్నా."
    )
    assert (
        orch_mod.build_initial_greeting(language="Telugu", honorific="అండి")
        == "Hello అండి, నేను MyShopzzy నుంచి Tarun మాట్లాడుతున్నా."
    )
    assert "నమస్కారం అండి" not in expected_stage1
    assert "website visitor" not in expected_stage1.lower()
    assert "Tarun" in orch_mod.OUTBOUND_GREETING_TEXTS["Hindi"]

    # Step B after opening reply asks for two minutes with honorific and never mixes sir + అండి
    step_b = orch_mod._analyze_sales_discovery_state(
        [{"role": "assistant", "content": expected_stage1}],
        "అవును చెప్పండి",
    )
    assert "ఒక two minutes మాట్లాడొచ్చా sir?" in step_b["opening_step_hint"]
    assert orch_mod._sanitize_voice_text_rules("ఒక two minutes మాట్లాడొచ్చా sir అండి?") == "ఒక two minutes మాట్లాడొచ్చా sir?"
    assert "నమస్కారం అండి" not in orch_mod._sanitize_voice_text_rules("నమస్కారం అండి! మేము Website Visitor కోసం call చేశాం.")
    assert "website visitor" not in orch_mod._sanitize_voice_text_rules("Hello Website Visitor!").lower()

    ai_q = orch_mod.classify_conversation_intent("మీరు robot ఆ?", [])
    assert ai_q["route"] == "ai_identity"
    busy_q = orch_mod.classify_conversation_intent("Busy గా ఉన్నాను.", [])
    assert busy_q["route"] == "polite_busy"
    wrong_q = orch_mod.classify_conversation_intent("Wrong number.", [])
    assert wrong_q["route"] == "polite_decline"

    for decline_msg in (
        "No thanks, I am not interested right now.",
        "I am busy right now, please do not call.",
        "వద్దు అండి, నాకు ఇంట్రెస్ట్ లేదు.",
        "नहीं चाहिए, मुझे अभी दिलचस्पी नहीं है।",
    ):
        dec = orch_mod.classify_conversation_intent(decline_msg, history2)
        assert dec["route"] == "polite_decline"
        assert dec["use_rag"] is False

    # Commission objection must NOT be misclassified as polite decline
    comm_obj = orch_mod.classify_conversation_intent("I don't want to pay 5% commission.", history2)
    assert comm_obj["route"] != "polite_decline"

    # Code-mixed Tenglish & Hindi discovery tracking must recognize website negation & business/channels
    s_tenglish = orch_mod._analyze_sales_discovery_state(
        [],
        "Hello Tarun, nenu clothing store run chestunnanu Instagram lo, website ledu.",
    )
    assert s_tenglish["known"]["business_type"] is True
    assert s_tenglish["known"]["selling_channels"] is True
    assert s_tenglish["known"]["existing_website"] is True
    assert "problem" in s_tenglish["missing_labels"][0]

    s_hindi = orch_mod._analyze_sales_discovery_state(
        [],
        "नमस्ते तरुण, मेरी कॉस्मेटिक्स की दुकान है और अभी सिर्फ व्हाट्सएप से बेचती हूँ।",
    )
    assert s_hindi["known"]["business_type"] is True
    assert s_hindi["known"]["selling_channels"] is True
    assert "website" in s_hindi["missing_labels"][0]

    # Turn 4: Multi-currency overseas seller -> International Plan hint
    s4 = orch_mod._analyze_sales_discovery_state(
        [],
        "We export clothing overseas and need multi-currency USD and INR billing without a website.",
    )
    assert "International Plan" in s4["plan_hint"]

    # Check _prepare_turn_context passes spoken summary & discovery step cleanly
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)
    db = SessionLocal()
    try:
        doc = KnowledgeDocument(
            id=uuid.uuid4(),
            name="MyShopzzy_Structured_Voice_KB.docx",
            document_title="MyShopzzy Voice KB",
            file_type="DOCX",
            file_size_bytes=512,
            processing_status="indexed",
            chunk_count=1,
        )
        db.add(doc)
        db.flush()
        db.add(
            DocumentChunk(
                id=uuid.uuid4(),
                document_id=doc.id,
                chunk_index=0,
                page_number=1,
                content=(
                    "KB_TOPIC: Pricing & Plans | MyShopzzy Annual Subscription Plans\n"
                    "Spoken Summary: Pro is ₹1,999/year, Advance is ₹2,999/year, and International is ₹9,599/year."
                ),
                token_count=20,
            )
        )
        db.commit()

        from app.services.knowledge_service import _invalidate_knowledge_caches

        _invalidate_knowledge_caches()
        out = asyncio.run(
            orch_mod._prepare_turn_context(
                db,
                query="What are your MyShopzzy plans?",
                history=history2,
                channel="telephone",
            )
        )
        assert out["intent_route"] == "company_specific"
        assert "CONSULTATIVE DISCOVERY STEP:" in out["system_prompt"]
        assert "Spoken Summary:" in out["system_prompt"]
        assert "50+ websites" in orch_mod._BUSINESS_CONNECTION_RULE

        from app.services import sarvam_stt_service as stt_mod, sarvam_tts_service as tts_mod

        trimmed = orch_mod._enforce_voice_turn_length(
            "Sentence one is crisp and short. Sentence two answers clearly! Sentence three should be cut off automatically because it makes the call turn way too long for voice playback.",
            language="English",
        )
        assert len(trimmed.split()) <= 26
        assert trimmed.endswith("!")

        # Strict 1-sentence limit for short customer acknowledgements & 2-sentence FAQ cache
        for ack in ("haa", "ok", "సరే", "చెప్పండి", "సరే చెప్పండి", "ok sir"):
            assert orch_mod._SHORT_ACK_ONLY_RE.match(ack) is not None
        one_sent = orch_mod._enforce_voice_turn_length(
            "సరే అండి, మీరు ఏ business చేస్తున్నారు? Online store ఉందా?",
            language="Telugu",
            max_sentences=1,
        )
        assert one_sent == "సరే అండి, మీరు ఏ business చేస్తున్నారు?"

        pro_faq = orch_mod._match_cached_voice_faq(
            query="Pro plan price ఎంత sir?",
            language="Telugu",
            honorific="sir",
            kb_ready=True,
        )
        assert (
            pro_faq is not None
            and "one thousand nine hundred ninety-nine rupees" in pro_faq
            and "one sixty-seven rupees" in pro_faq
        )
        feat_faq = orch_mod._match_cached_voice_faq(
            query="Features ఏమేం ఉంటాయి?",
            language="Telugu",
            honorific="sir",
            kb_ready=True,
        )
        # Generic feature questions must route through full business-grounded RAG explain mode
        assert feat_faq is None

        # Two response modes (short vs explain), no generic closers, no double reactions, varied filler pool
        assert orch_mod.classify_response_mode("haa ok", "general_knowledge", is_short_ack=True) == "short"
        assert orch_mod.classify_response_mode("POS ఏంటి?", "company_specific", is_short_ack=False) == "explain"
        assert orch_mod.classify_response_mode("delivery ఎలా?", "company_specific", is_short_ack=False) == "explain"

        explain_trim = orch_mod._enforce_voice_turn_length(
            "Sentence one gives specific details about POS cash card UPI GST. "
            "Sentence two adds barcode and offline billing support. "
            "Sentence three covers Shiprocket and Shipmozo shipping. "
            "Sentence four gives the Pro annual plan price of 1,999 rupees. "
            "Sentence five must be cut off before TTS.",
            language="English",
            max_sentences=4,
            word_cap=52,
        )
        assert "Sentence four" in explain_trim
        assert "Sentence five" not in explain_trim

        no_generic = orch_mod._strip_generic_followups(
            "POS లో cash, card, UPI మరియు GST billing వస్తుంది sir. ఇంకా details కావాలా sir?",
            allow_closing=False,
        )
        assert "కావాలా" not in no_generic

        no_double_rx = orch_mod.strip_leading_reaction("సరే sir, మీకు 10 images per product ఉంటాయి.")
        assert no_double_rx == "మీకు 10 images per product ఉంటాయి."

        mem = {"used_reactions": ["సూపర్"], "used_questions": ["మీకు already website ఉందా?"]}
        deduped = orch_mod.remove_repeated_turn_phrases(
            "సూపర్ sir! మీ products కి weight variants ఉంటాయి. మీకు already website ఉందా?",
            mem,
            filler_played=False,
            allow_closing=False,
        )
        assert "website ఉందా" not in deduped

        pool = tts_mod.get_filler_pool_texts(language="Telugu", honorific="sir")
        assert len(pool) >= 6
        assert all("ఒక్క second" not in p for p in pool)
        f1 = tts_mod._pick_unused_filler(language="Telugu", honorific="sir", used_fillers=[])
        f2 = tts_mod._pick_unused_filler(language="Telugu", honorific="sir", used_fillers=[f1])
        assert f1 and f2 and f1 != f2

        # Deterministic Stage 1-6 state machine & <=15s audio cap check
        sm_mem = {"stage": 1, "awaiting_callback_time": False, "used_reactions": []}
        s2 = orch_mod.advance_call_stage_machine(
            query="హలో చెప్పండి", call_memory=sm_mem, language="Telugu", honorific="sir", route="greeting"
        )
        assert s2["stage"] == 2 and "two minutes" in s2["reply"]
        s3 = orch_mod.advance_call_stage_machine(
            query="హా మాట్లాడొచ్చు", call_memory=sm_mem, language="Telugu", honorific="sir", route="general_knowledge"
        )
        assert s3["mode"] == "goal_guided" and s3["stage"] == 3 and s3["stage_label"] == "GOAL_DISCOVER_BUSINESS"
        s4 = orch_mod.advance_call_stage_machine(
            query="మాది vegetables shop", call_memory=sm_mem, language="Telugu", honorific="sir", route="discovery_reply"
        )
        assert s4["mode"] == "goal_guided" and s4["stage_label"] == "GOAL_DISCOVER_WEBSITE"
        assert s4["customer_profile"]["business_type"] == "Vegetables Shop"
        assert s4["crm_patch"]["business_type"] == "Vegetables Shop"
        s5 = orch_mod.advance_call_stage_machine(
            query="లేదండి, website లేదు. నేను WhatsApp లో orders తీసుకుంటున్నా",
            call_memory=sm_mem,
            language="Telugu",
            honorific="sir",
            route="discovery_reply",
        )
        assert s5["mode"] == "goal_guided"
        assert s5["customer_profile"]["has_website"] == "no"
        assert "WhatsApp" in s5["customer_profile"]["sales_channels"]
        # Must skip website & channel questions once both are extracted
        assert s5["stage_label"] in ("GOAL_DISCOVER_PROBLEM", "GOAL_EXPLAIN_VALUE")

        # Multi-fact single utterance extracts location + business_type + channels and skips them
        multi_mem = {"stage": 3, "awaiting_callback_time": False, "used_reactions": []}
        m1 = orch_mod.advance_call_stage_machine(
            query="నాకు Kukatpally లో vegetables shop ఉంది, Instagram లో కూడా sell చేస్తా",
            call_memory=multi_mem,
            language="Telugu",
            honorific="sir",
            route="discovery_reply",
        )
        assert m1["customer_profile"]["business_type"] == "Vegetables Shop"
        assert m1["customer_profile"]["location"] == "Kukatpally"
        assert "Instagram" in m1["customer_profile"]["sales_channels"]
        assert "shop" in m1["customer_profile"]["sales_channels"]
        assert m1["stage_label"] == "GOAL_DISCOVER_WEBSITE"

        # Audio duration cap prevents Explain Mode from exceeding 15s
        capped_15s = orch_mod._enforce_voice_turn_length(
            "MyShopzzy లో built-in POS billing ఉంది sir. "
            "ఇందులో cash card UPI మరియు GST bills వేయొచ్చు. "
            "మీ shop offline sales stock కూడా automatic గా sync అవుతుంది. "
            "అలాగే discounts మరియు delivery charges కూడా ఇక్కడే యాడ్ చేయొచ్చు sir.",
            language="Telugu",
            max_sentences=4,
            word_cap=30,
            max_audio_seconds=13.5,
        )
        assert orch_mod._estimate_speech_seconds(capped_15s) <= 13.5

        assert tts_mod.get_unified_voice_config(language="English", voice_id="tarun_te_narration").speaker == "tarun_te_narration"
        assert stt_mod._is_test_or_generic_customer_record("Vikram Existing Site E2E", "E2E-123") is True
        assert stt_mod._is_test_or_generic_customer_record("Srinivasulu", "CUST-99") is False
        assert stt_mod.detect_ambiguous_customer_name("Vikram", None, allow_name_ambiguity=False) is None

        # Demo booking: IST day/time parsing, Sunday & hours enforcement, digit-by-digit phone, decline & 6-step flow
        from datetime import datetime
        from zoneinfo import ZoneInfo

        ist = ZoneInfo("Asia/Kolkata")
        sat_morning = datetime(2026, 12, 12, 11, 0, tzinfo=ist)  # Saturday
        mon_morning = datetime(2026, 12, 14, 11, 0, tzinfo=ist)  # Monday

        # On Monday, రేపు -> Tuesday and ఎల్లుండి -> Wednesday
        rep = orch_mod.resolve_demo_day_ist("రేపు", now_ist=mon_morning)
        assert rep["status"] == "valid" and rep["weekday"] == "Tuesday" and rep["date_label"] == "15 December"
        ell = orch_mod.resolve_demo_day_ist("ఎల్లుండి", now_ist=mon_morning)
        assert ell["status"] == "valid" and ell["weekday"] == "Wednesday" and ell["date_label"] == "16 December"

        # On Saturday, రేపు falls on Sunday -> rejected with nearest Monday/Tuesday
        sun_tom = orch_mod.resolve_demo_day_ist("రేపు", now_ist=sat_morning)
        assert sun_tom["status"] == "outside_days" and "Monday" in sun_tom["nearest_options"][0][1]
        sun_exp = orch_mod.resolve_demo_day_ist("Sunday", now_ist=mon_morning)
        assert sun_exp["status"] == "outside_days"

        # Vague time -> natural open clarification (no fixed choices); out-of-hours rejected; 5 PM accepted
        vague_ev = orch_mod.resolve_demo_time_ist("evening", target_date=mon_morning.date(), now_ist=mon_morning)
        assert vague_ev["status"] == "vague" and "ఎన్ని గంటలకు" in vague_ev["prompt_suffix"] and "5 ఆ, 6 ఆ" not in vague_ev["prompt_suffix"]
        late_8 = orch_mod.resolve_demo_time_ist("8 PM", target_date=mon_morning.date(), now_ist=mon_morning)
        assert late_8["status"] == "outside_hours"
        early_9 = orch_mod.resolve_demo_time_ist("9 AM", target_date=mon_morning.date(), now_ist=mon_morning)
        assert early_9["status"] == "outside_hours"
        ok_5 = orch_mod.resolve_demo_time_ist("సాయంత్రం 5", target_date=mon_morning.date(), now_ist=mon_morning)
        assert ok_5["status"] == "valid" and ok_5["time_label"] == "5:00 PM"

        assert orch_mod.format_phone_for_tts("9876543210") == ("9876543210", "9 8 7 6 5, 4 3 2 1 0")

        # Decline path: never push more than once
        decl_mem = {
            "stage": 6,
            "business_type": "vegetables",
            "features_explained_count": 1,
            "force_stage_machine": True,
        }
        d1 = orch_mod.advance_demo_booking_machine(
            query="బాగుంది",
            call_memory=decl_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert d1["stage_label"] == "DEMO_OFFER" and "vegetables" in d1["reply"]
        d2 = orch_mod.advance_demo_booking_machine(
            query="వద్దు",
            call_memory=decl_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert d2["stage_label"] == "DEMO_OFFER_DECLINED_ASK_LATER" and "తర్వాత ఎప్పుడైనా" in d2["reply"]
        d3 = orch_mod.advance_demo_booking_machine(
            query="లేదు వద్దు",
            call_memory=decl_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert d3["stage_label"] == "DEMO_DECLINED_END" and d3["call_ended"] is True

        # "Okay, features ఏంటి?" when demo is offered must NOT assume yes (must reset idle & answer question FIRST)
        ambig_mem = {"stage": 6, "business_type": "vegetables", "features_explained_count": 1, "force_stage_machine": True}
        am0 = orch_mod.advance_demo_booking_machine(
            query="బాగుంది", call_memory=ambig_mem, language="Telugu", honorific="sir", route="kb_rag",
            customer_name="Ravi", customer_phone="9000011111", now_ist=mon_morning,
        )
        assert am0["stage_label"] == "DEMO_OFFER"
        am_q = orch_mod.advance_demo_booking_machine(
            query="Okay, features ఏంటి?", call_memory=ambig_mem, language="Telugu", honorific="sir", route="company_specific",
            customer_name="Ravi", customer_phone="9000011111", now_ist=mon_morning,
        )
        assert am_q is None and ambig_mem["demo_state"] == "idle"

        # Accepted full natural path including mid-booking question & single-question phone confirmation
        bk_mem = {
            "stage": 6,
            "business_type": "vegetables",
            "features_explained_count": 1,
            "force_stage_machine": True,
        }
        b_offer = orch_mod.advance_demo_booking_machine(
            query="బాగుంది",
            call_memory=bk_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert b_offer["stage_label"] == "DEMO_OFFER"
        b1 = orch_mod.advance_demo_booking_machine(
            query="హా చూస్తాను",
            call_memory=bk_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert b1["stage_label"] == "DEMO_STEP_1_DAY" and "రేపా లేక ఎల్లుండా" not in b1["reply"]
        b2 = orch_mod.advance_demo_booking_machine(
            query="రేపు",
            call_memory=bk_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert b2["stage_label"] == "DEMO_STEP_2_TIME" and "morning ఆ evening ఆ" not in b2["reply"] and "రేపు మంగళవారం" in b2["reply"]
        b3 = orch_mod.advance_demo_booking_machine(
            query="evening",
            call_memory=bk_mem,
            language="English",  # short loanword during Telugu call must keep Telugu
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert b3["stage_label"] == "DEMO_STEP_3_EXACT_TIME" and "ఎన్ని గంటలకు" in b3["reply"] and "5 ఆ, 6 ఆ" not in b3["reply"]
        assert bk_mem.get("booking_language") == "Telugu"
        b_q = orch_mod.advance_demo_booking_machine(
            query="Demo కి ఏమైనా charge ఉందా?",
            call_memory=bk_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert b_q["mode"] == "early_question" and "ఎన్ని గంటలకు" in b_q["return_question"] and "5 ఆ, 6 ఆ" not in b_q["return_question"]
        b4 = orch_mod.advance_demo_booking_machine(
            query="5 గంటలకు",
            call_memory=bk_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        # Name is already Ravi -> asks ONLY phone confirmation without re-asking name
        assert b4["stage_label"] == "DEMO_STEP_ASK_PHONE" and "number" in b4["reply"]
        b_alt = orch_mod.advance_demo_booking_machine(
            query="9876543210 కి call చేయండి",
            call_memory=bk_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert b_alt["stage_label"] == "DEMO_STEP_5_REPEAT_BOOKING" and "రేపు మంగళవారం సాయంత్రం 5 కి" in b_alt["reply"]
        assert "నేనే call చేసి demo చూపిస్తా" in b_alt["reply"]
        assert b_alt["crm_patch"]["follow_up_status"] == "Demo Scheduled"
        b6 = orch_mod.advance_demo_booking_machine(
            query="ok",
            call_memory=bk_mem,
            language="Telugu",
            honorific="sir",
            route="kb_rag",
            customer_name="Ravi",
            customer_phone="9000011111",
            now_ist=mon_morning,
        )
        assert b6["stage_label"] == "DEMO_STEP_6_END" and b6["call_ended"] is True and "రేపు మాట్లాడదాం!" in b6["reply"]

        # preserve_suffix keeps mid-booking return question even if already in used_questions + filler played
        preserved = orch_mod.remove_repeated_turn_phrases(
            "Demo పూర్తిగా free sir. సాయంత్రం ఎన్ని గంటలకు free గా ఉంటారు sir?",
            {"used_questions": ["సాయంత్రం ఎన్ని గంటలకు free గా ఉంటారు sir?"]},
            filler_played=True,
            preserve_suffix="సాయంత్రం ఎన్ని గంటలకు free గా ఉంటారు sir?",
        )
        assert "సాయంత్రం ఎన్ని గంటలకు free గా ఉంటారు sir?" in preserved

        # Barge-in real-word / short-ack classification & interrupted session memory replacement
        from app.api.routes import voice_ws as voice_ws_mod
        from app.services.memory_service import SessionMemoryService

        assert voice_ws_mod._is_short_backchannel_ack("హా") is True
        assert voice_ws_mod._is_short_backchannel_ack("ok") is True
        assert voice_ws_mod._is_short_backchannel_ack("ఆగండి, price ఎంత?") is False
        assert voice_ws_mod._count_real_barge_in_words("హా") == 0
        assert voice_ws_mod._count_real_barge_in_words("ఆగండి, price ఎంత?") >= 2

        mem_svc = SessionMemoryService()
        mem_svc.append_turn(10001, role="user", content="features చెప్పండి")
        mem_svc.append_turn(10001, role="ai", content="మీరు website చేసుకోవచ్చు. POS కూడా ఉంటుంది.")
        assert mem_svc.replace_last_ai_turn(10001, "మీరు website చేసుకోవచ్చు. [interrupted]") is True
        snap_turns = mem_svc.get_history(10001, max_turns=4)
        assert snap_turns[-1]["content"] == "మీరు website చేసుకోవచ్చు. [interrupted]"
        mem_svc.clear(10001)

        # Conversational rhythm: context-aware non-repeating reactions + backchannel pool
        used_r: list = []
        r_biz = tts_mod.pick_context_reaction(
            user_text="మాది vegetables shop",
            language="Telugu",
            honorific="sir",
            used_reactions=used_r,
        )
        assert r_biz and r_biz in tts_mod.get_reaction_pool_texts(language="Telugu", honorific="sir")
        used_r.append(r_biz)
        r_prob = tts_mod.pick_context_reaction(
            user_text="రోజూ WhatsApp orders కష్టం అవుతుంది",
            language="Telugu",
            honorific="sir",
            used_reactions=used_r,
        )
        assert r_prob and r_prob != r_biz
        bc_pool = tts_mod.get_backchannel_pool_texts(language="Telugu")
        assert len(bc_pool) >= 3
    finally:
        db.close()
        qdrant_module.reset_qdrant_client_cache()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
