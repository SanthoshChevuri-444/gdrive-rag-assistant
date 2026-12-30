
import sqlite3

from pathlib import Path

from app.config import settings


class MetadataDatabase:
    """
    Manages document and chunk metadata using SQLite.

    Documents table:
        Stores information about Google Drive documents.

    Chunks table:
        Stores text chunks and their corresponding FAISS IDs.
    """

    def __init__(self, database_path=None):

        if database_path is None:
            database_path = settings.DATABASE_PATH

        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()

    def get_connection(self):
        """
        Creates a new SQLite database connection.
        """

        connection = sqlite3.connect(
            str(self.database_path)
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        return connection

    def initialize_database(self):
        """
        Creates the required database tables if they
        do not already exist.
        """

        connection = self.get_connection()

        try:

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (

                    doc_id TEXT PRIMARY KEY,

                    file_name TEXT NOT NULL,

                    mime_type TEXT,

                    source TEXT NOT NULL DEFAULT 'gdrive',

                    modified_time TEXT,

                    content_hash TEXT,

                    sync_status TEXT NOT NULL DEFAULT 'synced',

                    last_synced_at TEXT
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (

                    vector_id INTEGER PRIMARY KEY AUTOINCREMENT,

                    doc_id TEXT NOT NULL,

                    chunk_index INTEGER NOT NULL,

                    chunk_text TEXT NOT NULL,

                    FOREIGN KEY (doc_id)
                        REFERENCES documents(doc_id)
                        ON DELETE CASCADE,

                    UNIQUE (doc_id, chunk_index)
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_chunks_doc_id
                ON chunks(doc_id)
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    start_page_token TEXT,
                    last_sync_at TEXT,
                    last_sync_status TEXT NOT NULL DEFAULT 'idle',
                    last_sync_error TEXT,
                    files_indexed INTEGER NOT NULL DEFAULT 0,
                    files_updated INTEGER NOT NULL DEFAULT 0,
                    files_deleted INTEGER NOT NULL DEFAULT 0,
                    files_skipped INTEGER NOT NULL DEFAULT 0,
                    files_failed INTEGER NOT NULL DEFAULT 0
                )
                """
            )

            connection.execute(
                """
                INSERT OR IGNORE INTO sync_state (id, last_sync_status)
                VALUES (1, 'idle')
                """
            )

            connection.commit()

        finally:

            connection.close()

    def save_document_chunks(
        self,
        metadata,
        chunks
    ):
        """
        Saves document metadata and its chunks.

        If the document already exists:
        1. Updates its metadata.
        2. Deletes its previous chunks.
        3. Inserts the new chunks.

        Returns the newly assigned FAISS vector IDs.

        All SQLite changes happen inside one transaction.
        """

        required_fields = [
            "doc_id",
            "file_name"
        ]

        for field in required_fields:

            if not metadata.get(field):
                raise ValueError(
                    f"Missing required metadata field: {field}"
                )

        if not isinstance(chunks, list):
            raise TypeError(
                "Chunks must be provided as a list."
            )

        for chunk in chunks:

            if not isinstance(chunk, str):
                raise TypeError(
                    "Every chunk must be a string."
                )

            if not chunk.strip():
                raise ValueError(
                    "Chunks cannot contain empty text."
                )

        connection = self.get_connection()

        try:

            # Start a transaction.
            with connection:

                connection.execute(
                    """
                    INSERT INTO documents (
                        doc_id,
                        file_name,
                        mime_type,
                        source,
                        modified_time,
                        content_hash,
                        sync_status,
                        last_synced_at
                    )

                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)

                    ON CONFLICT(doc_id)
                    DO UPDATE SET

                        file_name = excluded.file_name,
                        mime_type = excluded.mime_type,
                        source = excluded.source,
                        modified_time = excluded.modified_time,
                        content_hash = excluded.content_hash,
                        sync_status = excluded.sync_status,
                        last_synced_at = excluded.last_synced_at
                    """,

                    (
                        metadata["doc_id"],
                        metadata["file_name"],
                        metadata.get("mime_type"),
                        metadata.get("source", "gdrive"),
                        metadata.get("modified_time"),
                        metadata.get("content_hash"),
                        metadata.get("sync_status", "synced"),
                        metadata.get("last_synced_at")
                    )
                )

                # Remove previous chunks belonging
                # to this document.
                connection.execute(
                    """
                    DELETE FROM chunks
                    WHERE doc_id = ?
                    """,
                    (metadata["doc_id"],)
                )

                vector_ids = []

                # Insert the newly generated chunks.
                for index, chunk_text in enumerate(chunks):

                    cursor = connection.execute(
                        """
                        INSERT INTO chunks (
                            doc_id,
                            chunk_index,
                            chunk_text
                        )

                        VALUES (?, ?, ?)
                        """,

                        (
                            metadata["doc_id"],
                            index,
                            chunk_text
                        )
                    )

                    vector_ids.append(
                        cursor.lastrowid
                    )

            return vector_ids

        finally:

            connection.close()

    def get_chunks_by_vector_ids(self, vector_ids, filters=None):
        """
        Retrieves original chunk text using FAISS IDs, optionally filtered by metadata.
        """

        if not vector_ids:
            return []

        connection = self.get_connection()

        try:

            placeholders = ", ".join(
                ["?"] * len(vector_ids)
            )
            params = list(vector_ids)
            filter_clauses = []

            if filters:
                if filters.get("mime_type"):
                    filter_clauses.append("documents.mime_type = ?")
                    params.append(filters["mime_type"])
                if filters.get("file_name"):
                    filter_clauses.append("LOWER(documents.file_name) LIKE ?")
                    params.append(f"%{filters['file_name'].lower()}%")
                if filters.get("doc_ids"):
                    doc_placeholders = ", ".join(["?"] * len(filters["doc_ids"]))
                    filter_clauses.append(f"documents.doc_id IN ({doc_placeholders})")
                    params.extend(filters["doc_ids"])

            extra_where = ""
            if filter_clauses:
                extra_where = " AND " + " AND ".join(filter_clauses)

            query = f"""
                SELECT
                    chunks.vector_id,
                    chunks.doc_id,
                    chunks.chunk_index,
                    chunks.chunk_text,
                    documents.file_name,
                    documents.mime_type,
                    documents.modified_time

                FROM chunks

                JOIN documents
                ON chunks.doc_id = documents.doc_id

                WHERE chunks.vector_id IN ({placeholders})
                  AND documents.sync_status = 'synced'
                  {extra_where}
            """

            rows = connection.execute(
                query,
                params
            ).fetchall()

            # Preserve the order of the IDs returned by FAISS.
            rows_by_id = {
                row["vector_id"]: dict(row)
                for row in rows
            }

            return [
                rows_by_id[vector_id]
                for vector_id in vector_ids
                if vector_id in rows_by_id
            ]

        finally:

            connection.close()

    def get_document_vector_ids(self, doc_id):
        """
        Returns all FAISS IDs associated with a document.
        """

        connection = self.get_connection()

        try:

            rows = connection.execute(
                """
                SELECT vector_id
                FROM chunks
                WHERE doc_id = ?
                ORDER BY chunk_index
                """,

                (doc_id,)
            ).fetchall()

            return [
                row["vector_id"]
                for row in rows
            ]

        finally:

            connection.close()

    def get_document(self, doc_id):
        """
        Retrieves metadata for one document.
        """

        connection = self.get_connection()

        try:

            row = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE doc_id = ?
                """,

                (doc_id,)
            ).fetchone()

            if row is None:
                return None

            return dict(row)

        finally:

            connection.close()

    def get_all_documents(self):
        """
        Retrieves metadata for all stored documents.
        """

        connection = self.get_connection()

        try:

            rows = connection.execute(
                """
                SELECT *
                FROM documents
                ORDER BY file_name
                """
            ).fetchall()

            return [
                dict(row)
                for row in rows
            ]

        finally:

            connection.close()

    def delete_document(self, doc_id):
        """
        Deletes a document and all its associated chunks.

        Foreign key cascading handles chunk deletion.
        """

        connection = self.get_connection()

        try:

            with connection:

                cursor = connection.execute(
                    """
                    DELETE FROM documents
                    WHERE doc_id = ?
                    """,

                    (doc_id,)
                )

                return cursor.rowcount > 0

        finally:

            connection.close()

    def mark_document_failed(
        self,
        doc_id,
        file_name,
        mime_type=None,
        modified_time=None,
        last_synced_at=None,
    ):
        """
        Records a document that failed processing so its status is visible.
        """

        connection = self.get_connection()

        try:
            with connection:
                connection.execute(
                    """
                    INSERT INTO documents (
                        doc_id,
                        file_name,
                        mime_type,
                        source,
                        modified_time,
                        content_hash,
                        sync_status,
                        last_synced_at
                    )
                    VALUES (?, ?, ?, 'gdrive', ?, NULL, 'failed', ?)
                    ON CONFLICT(doc_id)
                    DO UPDATE SET
                        file_name = excluded.file_name,
                        mime_type = excluded.mime_type,
                        modified_time = excluded.modified_time,
                        sync_status = 'failed',
                        last_synced_at = excluded.last_synced_at
                    """,
                    (doc_id, file_name, mime_type, modified_time, last_synced_at),
                )
        finally:
            connection.close()

    def get_documents_with_chunk_counts(self):
        """
        Returns all documents along with their indexed chunk counts.
        """

        connection = self.get_connection()

        try:
            rows = connection.execute(
                """
                SELECT
                    documents.*,
                    COUNT(chunks.vector_id) AS chunk_count
                FROM documents
                LEFT JOIN chunks
                    ON documents.doc_id = chunks.doc_id
                GROUP BY documents.doc_id
                ORDER BY documents.last_synced_at DESC, documents.file_name ASC
                """
            ).fetchall()

            return [dict(row) for row in rows]
        finally:
            connection.close()

    def get_total_chunks(self):
        """
        Returns total number of indexed chunks in SQLite.
        """

        connection = self.get_connection()

        try:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM chunks"
            ).fetchone()
            return int(row["total"]) if row else 0
        finally:
            connection.close()

    def get_chunks_for_documents(self, doc_ids, limit=12):
        """
        Retrieves ordered chunks for specific synced documents.
        """

        if not doc_ids:
            return []

        connection = self.get_connection()

        try:
            placeholders = ", ".join(["?"] * len(doc_ids))
            rows = connection.execute(
                f"""
                SELECT
                    chunks.vector_id,
                    chunks.doc_id,
                    chunks.chunk_index,
                    chunks.chunk_text,
                    documents.file_name,
                    documents.mime_type,
                    documents.modified_time
                FROM chunks
                JOIN documents
                    ON chunks.doc_id = documents.doc_id
                WHERE chunks.doc_id IN ({placeholders})
                  AND documents.sync_status = 'synced'
                ORDER BY chunks.doc_id, chunks.chunk_index
                LIMIT ?
                """,
                [*doc_ids, limit],
            ).fetchall()

            return [dict(row) for row in rows]
        finally:
            connection.close()

    def get_sync_state(self):
        """
        Returns the persisted Google Drive synchronization state.
        """

        connection = self.get_connection()

        try:
            row = connection.execute(
                "SELECT * FROM sync_state WHERE id = 1"
            ).fetchone()
            if row is None:
                return {
                    "id": 1,
                    "start_page_token": None,
                    "last_sync_at": None,
                    "last_sync_status": "idle",
                    "last_sync_error": None,
                    "files_indexed": 0,
                    "files_updated": 0,
                    "files_deleted": 0,
                    "files_skipped": 0,
                    "files_failed": 0,
                }
            return dict(row)
        finally:
            connection.close()

    def update_sync_state(self, **kwargs):
        """
        Updates fields in the persisted sync_state row.
        """

        allowed_fields = {
            "start_page_token",
            "last_sync_at",
            "last_sync_status",
            "last_sync_error",
            "files_indexed",
            "files_updated",
            "files_deleted",
            "files_skipped",
            "files_failed",
        }

        updates = {k: v for k, v in kwargs.items() if k in allowed_fields}
        if not updates:
            return

        assignments = ", ".join(f"{field} = ?" for field in updates)
        values = list(updates.values())

        connection = self.get_connection()

        try:
            with connection:
                connection.execute(
                    f"UPDATE sync_state SET {assignments} WHERE id = 1",
                    values,
                )
        finally:
            connection.close()
