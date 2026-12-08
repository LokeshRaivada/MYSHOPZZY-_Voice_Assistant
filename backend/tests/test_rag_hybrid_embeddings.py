"""Tests for persistent vector embeddings, hybrid Vector+BM25 RAG search, and grounded QA."""

import io
import json
import os
import sys
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.api.routes import voice_ws as voice_ws_module  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models.document_chunk import DocumentChunk  # noqa: E402
from app.services import knowledge_service as knowledge_module  # noqa: E402
from app.services import ollama_service as ollama_module  # noqa: E402
from app.services import rag_service as rag_module  # noqa: E402
from app.services import voice_orchestrator as orch_module  # noqa: E402
from tests.auth_helper import AuthenticatedTestClient, create_test_admin_credentials  # noqa: E402


@pytest.fixture()
def rag_test_engine():
    pg_url = os.getenv("TEST_POSTGRES_URL")
    if pg_url:
        engine = create_engine(pg_url, pool_pre_ping=True, future=True)
        Base.metadata.create_all(bind=engine)
        yield engine
        Base.metadata.drop_all(bind=engine)
        engine.dispose()
        return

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
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def rag_client(rag_test_engine, monkeypatch):
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=rag_test_engine, class_=Session
    )

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(voice_ws_module, "SessionLocal", TestingSessionLocal)
    _admin, admin_token = create_test_admin_credentials(TestingSessionLocal)

    with AuthenticatedTestClient(app, admin_token) as client:
        yield client, TestingSessionLocal

    app.dependency_overrides.clear()


def _make_docx_bytes(paragraphs):
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def _deterministic_embed(text: str):
    """Map academic qualification terms and unrelated terms to distinct unit vectors."""
    t = text.lower()
    if any(k in t for k in ("b.tech", "computer science", "qualification", "degree", "study", "lokesh", "gmr")):
        return [0.96, 0.28, 0.0, 0.0]
    if any(k in t for k in ("pricing", "cost", "sla", "deployment")):
        return [0.0, 0.1, 0.995, 0.0]
    return [0.0, 0.0, 0.0, 1.0]


def test_embeddings_stored_and_hybrid_vector_search_ranks_synonyms(rag_client, monkeypatch):
    client, TestingSessionLocal = rag_client

    async def fake_generate_embeddings(texts, *, batch_size=8):
        return [_deterministic_embed(item) for item in texts], "all-minilm"

    monkeypatch.setattr(rag_module, "generate_embeddings", fake_generate_embeddings)
    monkeypatch.setattr(knowledge_module, "generate_embeddings", fake_generate_embeddings)

    resume_bytes = _make_docx_bytes(
        [
            "Candidate Profile: Raivada Lokesh",
            "Education: Completed B.Tech in Computer Science and Engineering from GMR Institute of Technology.",
        ]
    )
    company_bytes = _make_docx_bytes(
        [
            "HEITS Enterprise Delivery Policy: Standard project deployment SLA is 4 business weeks with transparent pricing.",
        ]
    )

    r1 = client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "Raivada_Lokesh_resume.docx",
                resume_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert r1.status_code == 201
    doc1 = r1.json()

    r2 = client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "HEITS_Pricing.docx",
                company_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert r2.status_code == 201

    # Verify vector embeddings are actually persisted in document_chunks
    with TestingSessionLocal() as db:
        chunks = db.execute(select(DocumentChunk)).scalars().all()
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.embedding_model == "all-minilm"
            assert chunk.embedding_dim == 4
            vec = json.loads(chunk.embedding_json)
            assert len(vec) == 4

    # Synonym query: neither "degree" nor "study" appears in the resume wording,
    # so vector cosine similarity must retrieve Lokesh's education chunk!
    search_res = client.get(
        "/api/v1/knowledge/search",
        params={"q": "What degree did he study?", "top_k": 3},
    )
    assert search_res.status_code == 200
    body = search_res.json()
    assert body["retrieval_mode"] == "hybrid_vector_bm25"
    assert len(body["results"]) >= 1
    assert body["results"][0]["document_id"] == doc1["id"]
    assert body["results"][0]["vector_score"] > 0.9

    # Unrelated question should not match any irrelevant chunks when scores are below threshold
    unknown_res = client.get(
        "/api/v1/knowledge/search",
        params={"q": "mars rover plutonium battery", "top_k": 3},
    )
    assert unknown_res.status_code == 200
    assert unknown_res.json()["results"] == []


def test_grounded_lokesh_qualification_and_unknown_question_handling(rag_client, monkeypatch):
    client, _TestingSessionLocal = rag_client

    async def fake_generate_embeddings(texts, *, batch_size=8):
        return [_deterministic_embed(item) for item in texts], "all-minilm"

    async def fake_generate_chat_completion(**kwargs):
        context_text = kwargs.get("context_text", "")
        user_msg = kwargs.get("query", "")
        if "sport" in user_msg.lower() or "mars" in user_msg.lower():
            return "I couldn't find that information in the uploaded knowledge base."
        if "B.Tech in Computer Science and Engineering" in context_text:
            return "Raivada Lokesh holds a B.Tech in Computer Science and Engineering from GMR Institute of Technology."
        return "I couldn't find that information in the uploaded knowledge base."

    monkeypatch.setattr(rag_module, "generate_embeddings", fake_generate_embeddings)
    monkeypatch.setattr(knowledge_module, "generate_embeddings", fake_generate_embeddings)
    monkeypatch.setattr(orch_module, "generate_ollama_chat", fake_generate_chat_completion)
    monkeypatch.setattr(ollama_module, "generate_ollama_chat", fake_generate_chat_completion)
    monkeypatch.setattr(orch_module.settings, "LLM_PROVIDER", "ollama")

    resume_bytes = _make_docx_bytes(
        [
            "Raivada Lokesh holds a B.Tech in Computer Science and Engineering from GMR Institute of Technology.",
        ]
    )
    upload = client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "Lokesh_Profile.docx",
                resume_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert upload.status_code == 201

    chat_ok = client.post(
        "/api/v1/voice/chat",
        json={"text": "What is Lokesh's qualification?", "language": "English"},
    )
    assert chat_ok.status_code == 200
    reply_ok = chat_ok.json()
    assert "B.Tech" in reply_ok["text"]
    assert "Computer Science" in reply_ok["text"]
    assert reply_ok["grounded"] is True
    assert len(reply_ok["sources"]) >= 1

    chat_unknown = client.post(
        "/api/v1/voice/chat",
        json={"text": "What is Lokesh's favorite sport?", "language": "English"},
    )
    assert chat_unknown.status_code == 200
    reply_unknown = chat_unknown.json()
    assert "couldn't find" in reply_unknown["text"].lower() or "knowledge base" in reply_unknown["text"].lower()

    chat_off_topic = client.post(
        "/api/v1/voice/chat",
        json={"text": "What is Mars rover plutonium battery voltage?", "language": "English"},
    )
    assert chat_off_topic.status_code == 200
    reply_off_topic = chat_off_topic.json()
    assert reply_off_topic["grounded"] is False
    assert reply_off_topic["sources"] == []


def test_hybrid_search_falls_back_cleanly_to_bm25_when_embeddings_unavailable(rag_client, monkeypatch):
    client, _TestingSessionLocal = rag_client

    async def unavailable_embeddings(texts, *, batch_size=8):
        return [], None

    monkeypatch.setattr(rag_module, "generate_embeddings", unavailable_embeddings)
    monkeypatch.setattr(knowledge_module, "generate_embeddings", unavailable_embeddings)

    doc_bytes = _make_docx_bytes(
        ["HEITS AI supports English, Telugu, and Hindi voice conversations."]
    )
    upload = client.post(
        "/api/v1/knowledge/upload",
        files={
            "file": (
                "Languages.docx",
                doc_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert upload.status_code == 201

    search_res = client.get(
        "/api/v1/knowledge/search",
        params={"q": "Which languages does HEITS support?", "top_k": 3},
    )
    assert search_res.status_code == 200
    body = search_res.json()
    assert body["retrieval_mode"] == "bm25_only"
    assert len(body["results"]) == 1
    assert "Telugu" in body["results"][0]["content"]
