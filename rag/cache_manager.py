
import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CACHE_DIR = PROJECT_ROOT / "knowledge_base" / "documents" / "cache"
DATABASE_PATH = CACHE_DIR / "document_cache.db"


class DocumentCache:

    def __init__(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    def _connect(self):
        conn = sqlite3.connect(DATABASE_PATH, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _initialize_database(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS cached_documents (
                    source_url TEXT PRIMARY KEY,
                    title TEXT,
                    content_type TEXT,
                    cache_path TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    publication_date TEXT
                )
            """)
            # Migrate existing DBs safely if publication_date column is missing.
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(cached_documents)").fetchall()
            }
            if "publication_date" not in columns:
                connection.execute(
                    "ALTER TABLE cached_documents ADD COLUMN publication_date TEXT"
                )
            connection.commit()

    def _get_cache_path(self, url):
        url_hash = hashlib.sha256(url.encode()).hexdigest()
        return CACHE_DIR / f"{url_hash}.json"

    def save(self, document):
        """Save extracted document content and its metadata."""

        url = document["source_url"]
        cache_path = self._get_cache_path(url)

        content = json.dumps(
            document,
            ensure_ascii=False,
            indent=2
        )

        # Hash document text so identical content yields identical hashes across fetches.
        text_payload = document.get("text", "")
        content_hash = hashlib.sha256(
            (text_payload if isinstance(text_payload, str) else content).encode("utf-8")
        ).hexdigest()

        cache_path.write_text(content, encoding="utf-8")

        with self._connect() as connection:
            connection.execute("""
                INSERT OR REPLACE INTO cached_documents
                (source_url, title, content_type, cache_path,
                 fetched_at, content_hash, publication_date)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                url,
                document.get("title", ""),
                document.get("content_type", ""),
                str(cache_path),
                document["fetched_at"],
                content_hash,
                document.get("publication_date"),
            ))
            connection.commit()

        return str(cache_path)

    def get(self, url, max_age_days=None):
        """
        Return cached content if it exists and is fresh.

        Default freshness:
        HTML: 1 day
        PDF: 7 days
        """

        with self._connect() as connection:
            row = connection.execute("""
                SELECT title, content_type, cache_path, fetched_at
                FROM cached_documents
                WHERE source_url = ?
            """, (url,)).fetchone()

        if not row:
            return None

        title, content_type, cache_path, fetched_at = row

        path = Path(cache_path)

        if not path.exists():
            return None

        try:
            fetched_time = datetime.fromisoformat(fetched_at)

            if fetched_time.tzinfo is None:
                fetched_time = fetched_time.replace(tzinfo=timezone.utc)

            if max_age_days is None:
                max_age_days = 1 if content_type == "html" else 7

            age_limit = datetime.now(timezone.utc) - timedelta(
                days=max_age_days
            )

            if fetched_time < age_limit:
                return None

            document = json.loads(path.read_text(encoding="utf-8"))
            return document

        except (ValueError, OSError, json.JSONDecodeError):
            return None

    def delete(self, url):
        """Delete a cached document, any saved local PDF inside CACHE_DIR, and its metadata."""

        with self._connect() as connection:
            row = connection.execute("""
                SELECT cache_path
                FROM cached_documents
                WHERE source_url = ?
            """, (url,)).fetchone()

            connection.execute("""
                DELETE FROM cached_documents
                WHERE source_url = ?
            """, (url,))

            connection.commit()

        if row:
            path = Path(row[0])
            cache_root = CACHE_DIR.resolve()
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    local_pdf = data.get("local_path")
                    if local_pdf:
                        pdf_path = Path(local_pdf).resolve()
                        if pdf_path.is_file() and cache_root in pdf_path.parents:
                            pdf_path.unlink()
                except (OSError, json.JSONDecodeError, ValueError):
                    pass
                path.unlink()

    def list_cached_documents(self):
        """List cached document metadata."""

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT source_url, title, content_type, fetched_at, publication_date
                FROM cached_documents
                ORDER BY fetched_at DESC
            """).fetchall()

        return [
            {
                "source_url": row[0],
                "title": row[1],
                "content_type": row[2],
                "fetched_at": row[3],
                "publication_date": row[4],
            }
            for row in rows
        ]
