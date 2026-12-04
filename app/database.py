
import os
import json
import hashlib
import hmac
import uuid
from typing import Optional, List, Dict, Any

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.environ.get("DATABASE_URL", "")


def get_connection():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not configured.")

    return psycopg.connect(
        DATABASE_URL,
        row_factory=dict_row,
        sslmode="require",
        connect_timeout=15
    )


def hash_password(password: str) -> str:
    salt = os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100000
    ).hex()
    return f"{salt}:{dk}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, dk = stored_hash.split(":")
        check = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            100000
        ).hex()
        return hmac.compare_digest(check, dk)
    except Exception:
        return False


def init_db():
    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id BIGSERIAL PRIMARY KEY,
                    user_id TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_size BIGINT NOT NULL,
                    file_path TEXT NOT NULL,
                    total_pages INTEGER DEFAULT 1,
                    chunk_count INTEGER DEFAULT 0,
                    uploaded_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(user_id, file_hash)
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id BIGSERIAL PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    sources TEXT DEFAULT '[]',
                    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
                )
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_user
                ON documents(user_id)
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_history_user
                ON chat_history(user_id)
            """)

            cursor.execute(
                "ALTER TABLE users ENABLE ROW LEVEL SECURITY"
            )
            cursor.execute(
                "ALTER TABLE documents ENABLE ROW LEVEL SECURITY"
            )
            cursor.execute(
                "ALTER TABLE chat_history ENABLE ROW LEVEL SECURITY"
            )


# --- User Management ---

def create_user(
    name: str,
    email: str,
    password: str
) -> Dict[str, Any]:

    email_clean = email.strip().lower()
    name_clean = name.strip()
    user_id = str(uuid.uuid4())
    pw_hash = hash_password(password)

    try:
        with get_connection() as conn:
            conn.execute("""
                INSERT INTO users
                (user_id, name, email, password_hash)
                VALUES (%s, %s, %s, %s)
            """, (
                user_id,
                name_clean,
                email_clean,
                pw_hash
            ))

    except psycopg.errors.UniqueViolation:
        raise ValueError(
            "An account with this email/username already exists."
        )

    return {
        "user_id": user_id,
        "name": name_clean,
        "email": email_clean
    }


def authenticate_user(
    email: str,
    password: str
) -> Optional[Dict[str, Any]]:

    email_clean = email.strip().lower()

    with get_connection() as conn:
        row = conn.execute("""
            SELECT * FROM users WHERE email = %s
        """, (email_clean,)).fetchone()

    if not row:
        return None

    if verify_password(password, row["password_hash"]):
        return {
            "user_id": row["user_id"],
            "name": row["name"],
            "email": row["email"]
        }

    return None


def get_user_by_id(
    user_id: str
) -> Optional[Dict[str, Any]]:

    with get_connection() as conn:
        return conn.execute("""
            SELECT user_id, name, email, created_at
            FROM users
            WHERE user_id = %s
        """, (user_id,)).fetchone()


# --- Document Management ---

def get_document_by_hash(
    user_id: str,
    file_hash: str
) -> Optional[Dict[str, Any]]:

    with get_connection() as conn:
        return conn.execute("""
            SELECT * FROM documents
            WHERE user_id = %s AND file_hash = %s
        """, (user_id, file_hash)).fetchone()


def get_document_by_id(
    user_id: str,
    doc_id: str
) -> Optional[Dict[str, Any]]:

    with get_connection() as conn:
        return conn.execute("""
            SELECT * FROM documents
            WHERE user_id = %s AND doc_id = %s
        """, (user_id, doc_id)).fetchone()


def insert_document(
    user_id: str,
    doc_id: str,
    filename: str,
    file_hash: str,
    file_size: int,
    file_path: str,
    total_pages: int,
    chunk_count: int
) -> Dict[str, Any]:

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO documents (
                doc_id, user_id, filename,
                file_hash, file_size, file_path,
                total_pages, chunk_count
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            doc_id,
            user_id,
            filename,
            file_hash,
            file_size,
            file_path,
            total_pages,
            chunk_count
        ))

    return {
        "doc_id": doc_id,
        "user_id": user_id,
        "filename": filename,
        "file_hash": file_hash,
        "file_size": file_size,
        "file_path": file_path,
        "total_pages": total_pages,
        "chunk_count": chunk_count
    }


def get_all_documents(
    user_id: str
) -> List[Dict[str, Any]]:

    with get_connection() as conn:
        return conn.execute("""
            SELECT * FROM documents
            WHERE user_id = %s
            ORDER BY uploaded_at DESC
        """, (user_id,)).fetchall()


def delete_document_record(
    user_id: str,
    doc_id: str
) -> bool:

    with get_connection() as conn:
        cursor = conn.execute("""
            DELETE FROM documents
            WHERE user_id = %s AND doc_id = %s
        """, (user_id, doc_id))

        return cursor.rowcount > 0


# --- Chat History Management ---

def insert_chat_history(
    user_id: str,
    question: str,
    answer: str,
    sources: List[Dict[str, Any]]
) -> int:

    sources_json = json.dumps(sources)

    with get_connection() as conn:
        row = conn.execute("""
            INSERT INTO chat_history
            (user_id, question, answer, sources)
            VALUES (%s, %s, %s, %s)
            RETURNING id
        """, (
            user_id,
            question,
            answer,
            sources_json
        )).fetchone()

        return row["id"]


def get_all_chat_history(
    user_id: str
) -> List[Dict[str, Any]]:

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM chat_history
            WHERE user_id = %s
            ORDER BY created_at ASC, id ASC
        """, (user_id,)).fetchall()

    results = []

    for row in rows:
        item = dict(row)

        try:
            item["sources"] = json.loads(
                item.get("sources", "[]")
            )
        except Exception:
            item["sources"] = []

        results.append(item)

    return results


def delete_all_chat_history(user_id: str) -> bool:

    with get_connection() as conn:
        conn.execute("""
            DELETE FROM chat_history
            WHERE user_id = %s
        """, (user_id,))

    return True
