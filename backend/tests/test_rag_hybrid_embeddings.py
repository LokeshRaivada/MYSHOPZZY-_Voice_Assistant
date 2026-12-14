"""Tests for Qdrant vector DB storage, customer isolation, Gemini 2.5 Flash RAG, and migration."""

import io
import os
import sys
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app.models  # noqa: F401, E402
from app.api.routes import voice_ws as voice_ws_module  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models.customer import Customer  # noqa: E402
from app.services import knowledge_service as knowledge_module  # noqa: E402
from app.services import qdrant_service as qdrant_module  # noqa: E402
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
def rag_client(rag_test_engine, tmp_path, monkeypatch):
    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(qdrant_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant"))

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

    qdrant_module.reset_qdrant_client_cache()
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
    t = text.lower()
    if any(k in t for k in ("b.tech", "computer science", "qualification", "degree", "study", "lokesh", "gmr")):
        return [0.96, 0.28, 0.0, 0.0]
    if any(k in t for k in ("pricing", "cost", "sla", "deployment")):
        return [0.0, 0.1, 0.995, 0.0]
    if any(k in t for k in ("secret", "alice", "private")):
        return [0.0, 0.98, 0.1, 0.1]
    return [0.0, 0.0, 0.0, 1.0]


def test_qdrant_storage_tenant_filtering_and_reindex_deduplication(rag_client, monkeypatch):
    client, TestingSessionLocal = rag_client

    async def fake_generate_embeddings(texts, *, task_type="RETRIEVAL_DOCUMENT", batch_size=16):
        return [_deterministic_embed(item) for item in texts], "gemini-embedding-2"

    monkeypatch.setattr(rag_module, "generate_embeddings", fake_generate_embeddings)
    monkeypatch.setattr(knowledge_module, "generate_embeddings", fake_generate_embeddings)

    with TestingSessionLocal() as db:
        cust_a = Customer(name="Alice Kunde", customer_type="Returning Customer")
        cust_b = Customer(name="Bob Reddy", customer_type="New Customer")
        db.add_all([cust_a, cust_b])
        db.commit()
        cust_a_id = str(cust_a.id)
        cust_b_id = str(cust_b.id)

    resume_bytes = _make_docx_bytes(
        [
            "Candidate Profile: Raivada Lokesh",
            "Education: Completed B.Tech in Computer Science and Engineering from GMR Institute of Technology.",
        ]
    )
    alice_doc_bytes = _make_docx_bytes(["Private agreement for Alice Kunde: secret billing rate $500."])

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
        f"/api/v1/knowledge/upload?customer_id={cust_a_id}",
        files={
            "file": (
                "Alice_Private.docx",
                alice_doc_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert r2.status_code == 201
    doc2 = r2.json()

    # Reindexing does not create duplicate vectors in Qdrant
    reindexed = client.post(f"/api/v1/knowledge/documents/{doc1['id']}/reindex")
    assert reindexed.status_code == 200
    assert qdrant_module._count_document_points_sync(doc1["id"]) == doc1["chunk_count"]

    # Synonym query matches Lokesh qualification semantically from Qdrant
    search_res = client.get(
        "/api/v1/knowledge/search",
        params={"q": "What degree did he study?", "top_k": 3},
    )
    assert search_res.status_code == 200
    body = search_res.json()
    assert body["retrieval_mode"] == "qdrant_hybrid"
    assert len(body["results"]) >= 1
    assert body["results"][0]["document_id"] == doc1["id"]

    # Customer isolation: Bob must NOT retrieve Alice's private document
    bob_search = client.get(
        "/api/v1/knowledge/search",
        params={"q": "secret billing rate for Alice", "top_k": 3, "customer_id": cust_b_id},
    )
    assert bob_search.status_code == 200
    bob_doc_ids = {item["document_id"] for item in bob_search.json()["results"]}
    assert doc2["id"] not in bob_doc_ids

    # Delete removes points from Qdrant cleanly
    assert client.delete(f"/api/v1/knowledge/documents/{doc2['id']}").status_code == 204
    assert qdrant_module._count_document_points_sync(doc2["id"]) == 0


def test_grounded_lokesh_qualification_and_unknown_question_handling(rag_client, monkeypatch):
    client, _TestingSessionLocal = rag_client

    async def fake_generate_embeddings(texts, *, task_type="RETRIEVAL_DOCUMENT", batch_size=16):
        return [_deterministic_embed(item) for item in texts], "gemini-embedding-2"

    async def fake_gemini_chat(**kwargs):
        context_text = kwargs.get("context_text", "")
        user_msg = kwargs.get("query", "")
        if "sport" in user_msg.lower() or "mars" in user_msg.lower():
            return "That information is not available in the uploaded documents."
        if "B.Tech in Computer Science and Engineering" in context_text:
            return "Raivada Lokesh holds a B.Tech in Computer Science and Engineering from GMR Institute of Technology."
        return "That information is not available in the uploaded documents."

    monkeypatch.setattr(rag_module, "generate_embeddings", fake_generate_embeddings)
    monkeypatch.setattr(knowledge_module, "generate_embeddings", fake_generate_embeddings)
    monkeypatch.setattr(orch_module, "generate_gemini_chat", fake_gemini_chat)
    monkeypatch.setattr(orch_module.settings, "GEMINI_API_KEY", "test-gemini-key")

    resume_bytes = _make_docx_bytes(
        ["Raivada Lokesh holds a B.Tech in Computer Science and Engineering from GMR Institute of Technology."]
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
    assert reply_ok["mode"] == "gemini"
    assert reply_ok["grounded"] is True

    chat_unknown = client.post(
        "/api/v1/voice/chat",
        json={"text": "What is Lokesh's favorite sport?", "language": "English"},
    )
    assert chat_unknown.status_code == 200
    assert "not available" in chat_unknown.json()["text"].lower()


def test_hybrid_search_falls_back_cleanly_to_bm25_when_embeddings_unavailable(rag_client, monkeypatch):
    client, _TestingSessionLocal = rag_client

    async def unavailable_embeddings(texts, *, task_type="RETRIEVAL_DOCUMENT", batch_size=16):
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
