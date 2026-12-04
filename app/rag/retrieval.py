
import os
import json
from typing import List, Dict, Any, Optional
from threading import Lock

from dotenv import load_dotenv
from fastembed import TextEmbedding

from app.database import get_connection

load_dotenv()

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "academic_knowledge_base"
CHROMA_DIR = "Supabase PostgreSQL / pgvector"

_embedding_model = None
_model_lock = Lock()


def get_embedding_model():
    global _embedding_model

    with _model_lock:
        if _embedding_model is None:
            _embedding_model = TextEmbedding(
                model_name=EMBEDDING_MODEL_NAME,
                cache_dir=os.environ.get(
                    "EMBEDDING_CACHE_DIR",
                    "/tmp/embedding_cache"
                ),
                threads=1
            )

    return _embedding_model


def init_vector_store():
    with get_connection() as conn:
        conn.execute(
            "SET search_path TO public, extensions"
        )

        conn.execute("""
            CREATE EXTENSION IF NOT EXISTS vector
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                chunk_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                page INTEGER DEFAULT 1,
                content TEXT NOT NULL,
                embedding vector(384) NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_user
            ON document_chunks(user_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_document
            ON document_chunks(user_id, doc_id)
        """)

        conn.execute("""
            ALTER TABLE document_chunks
            ENABLE ROW LEVEL SECURITY
        """)


def add_chunks_to_vector_store(
    chunks: List[Dict[str, Any]]
) -> int:

    if not chunks:
        return 0

    init_vector_store()
    model = get_embedding_model()

    with get_connection() as conn:
        conn.execute(
            "SET search_path TO public, extensions"
        )

        for start in range(0, len(chunks), 8):
            batch = chunks[start:start + 8]
            texts = [c["text"] for c in batch]

            embeddings = list(
                model.embed(texts, batch_size=8)
            )

            records = []

            for chunk, embedding in zip(batch, embeddings):
                meta = chunk["metadata"]

                records.append((
                    chunk["chunk_id"],
                    meta["user_id"],
                    meta["doc_id"],
                    meta["filename"],
                    meta.get("page", 1),
                    chunk["text"],
                    json.dumps(embedding.tolist())
                ))

            with conn.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO document_chunks (
                        chunk_id,
                        user_id,
                        doc_id,
                        filename,
                        page,
                        content,
                        embedding
                    )
                    VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s::vector
                    )
                    ON CONFLICT (chunk_id)
                    DO UPDATE SET
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding
                    WHERE document_chunks.user_id
                          = EXCLUDED.user_id
                """, records)

    return len(chunks)


def retrieve_top_chunks(
    query: str,
    user_id: Optional[str] = None,
    top_k: int = 4
) -> List[Dict[str, Any]]:

    if not user_id:
        raise ValueError("User ID is required.")

    init_vector_store()

    with get_connection() as conn:
        exists = conn.execute("""
            SELECT 1
            FROM document_chunks
            WHERE user_id = %s
            LIMIT 1
        """, (user_id,)).fetchone()

    if not exists:
        return []

    model = get_embedding_model()

    embedding = next(
        iter(model.embed([query], batch_size=1))
    )

    query_vector = json.dumps(embedding.tolist())

    with get_connection() as conn:
        conn.execute(
            "SET search_path TO public, extensions"
        )

        rows = conn.execute("""
            SELECT
                chunk_id,
                user_id,
                doc_id,
                filename,
                page,
                content,
                embedding <=> %s::vector AS distance
            FROM document_chunks
            WHERE user_id = %s
            ORDER BY distance ASC
            LIMIT %s
        """, (
            query_vector,
            user_id,
            max(1, min(top_k, 20))
        )).fetchall()

    retrieved = []

    for row in rows:
        retrieved.append({
            "chunk_id": row["chunk_id"],
            "text": row["content"],
            "metadata": {
                "user_id": row["user_id"],
                "doc_id": row["doc_id"],
                "filename": row["filename"],
                "page": row["page"],
                "chunk_id": row["chunk_id"]
            },
            "distance": float(row["distance"])
        })

    return retrieved


def delete_document_vectors(
    doc_id: str,
    user_id: Optional[str] = None
) -> None:

    if not user_id:
        raise ValueError("User ID is required.")

    init_vector_store()

    with get_connection() as conn:
        conn.execute("""
            DELETE FROM document_chunks
            WHERE doc_id = %s AND user_id = %s
        """, (doc_id, user_id))


def reset_user_vectors(user_id: str) -> None:

    if not user_id:
        raise ValueError("User ID is required.")

    init_vector_store()

    with get_connection() as conn:
        conn.execute("""
            DELETE FROM document_chunks
            WHERE user_id = %s
        """, (user_id,))


def count_user_vectors(user_id: str) -> int:

    if not user_id:
        raise ValueError("User ID is required.")

    init_vector_store()

    with get_connection() as conn:
        row = conn.execute("""
            SELECT COUNT(*) AS total
            FROM document_chunks
            WHERE user_id = %s
        """, (user_id,)).fetchone()

    return int(row["total"])


class VectorStore:
    def count(self, user_id: str) -> int:
        return count_user_vectors(user_id)


def get_collection():
    init_vector_store()
    return VectorStore()


def reset_collection():
    raise RuntimeError(
        "Global reset is disabled. Use reset_user_vectors."
    )
