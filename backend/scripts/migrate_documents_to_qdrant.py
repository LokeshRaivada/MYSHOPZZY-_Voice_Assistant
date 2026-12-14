"""Resumable, idempotent migration of PostgreSQL knowledge_documents into Qdrant."""

import asyncio
import sys
from pathlib import Path

from sqlalchemy import select

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.database import SessionLocal
from app.models.knowledge_document import KnowledgeDocument
from app.services.knowledge_service import KnowledgeService
from app.services.qdrant_service import count_document_points


async def migrate_all(*, force: bool = False) -> None:
    if SessionLocal is None:
        raise RuntimeError("DATABASE_URL is not configured.")

    with SessionLocal() as db:
        docs = list(
            db.execute(
                select(KnowledgeDocument).order_by(KnowledgeDocument.created_at.asc())
            )
            .scalars()
            .all()
        )
        service = KnowledgeService(db)
        print(f"Found {len(docs)} knowledge document(s) in PostgreSQL.")

        migrated = 0
        skipped = 0
        failed = 0

        for doc in docs:
            existing_points = await count_document_points(str(doc.id))
            if (
                not force
                and doc.processing_status == "indexed"
                and doc.chunk_count > 0
                and existing_points == doc.chunk_count
            ):
                skipped += 1
                print(f"[SKIP] {doc.name} ({existing_points}/{doc.chunk_count} vectors verified in Qdrant)")
                continue

            updated = await service.reindex_document(doc.id)
            verified_points = await count_document_points(str(updated.id))
            if updated.processing_status == "indexed" and verified_points > 0:
                migrated += 1
                print(
                    f"[OK]   {updated.name}: {updated.chunk_count} PostgreSQL chunks -> "
                    f"{verified_points} Qdrant vectors verified"
                )
            elif updated.processing_status == "indexed":
                # GEMINI_API_KEY absent -> PostgreSQL chunks preserved without deleting existing records
                skipped += 1
                print(
                    f"[HOLD] {updated.name}: {updated.chunk_count} PostgreSQL chunks preserved "
                    "(awaiting GEMINI_API_KEY to populate Qdrant vectors)"
                )
            else:
                failed += 1
                print(f"[WARN] {updated.name}: status={updated.processing_status}")

        print(f"Migration complete: migrated={migrated}, skipped/held={skipped}, failed={failed}")


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    asyncio.run(migrate_all(force=force_flag))
