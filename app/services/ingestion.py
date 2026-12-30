import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.connectors.google_drive import (
    SUPPORTED_MIME_TYPES,
    download_drive_file,
    get_changes_start_page_token,
    list_drive_changes,
    list_drive_files,
)
from app.database.metadata import MetadataDatabase
from app.embedding.embedder import generate_embeddings
from app.processing.chunker import chunk_document
from app.processing.document_loader import extract_text
from app.processing.text_cleaner import clean_text
from app.search.vector_store import FaissVectorStore

logger = logging.getLogger(__name__)


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


class IngestionService:
    """
    Coordinates end-to-end document ingestion and incremental synchronization
    from Google Drive into SQLite and FAISS.
    """

    def __init__(self, db=None, vector_store=None):
        self.db = db or MetadataDatabase()
        self.vector_store = vector_store or FaissVectorStore()

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _remove_local_files(self, doc_id: str) -> None:
        storage_dir = Path(settings.DOCUMENT_STORAGE_PATH)
        if not storage_dir.exists():
            return
        for path in storage_dir.glob(f"{doc_id}_*"):
            try:
                path.unlink()
            except OSError:
                logger.warning("Failed to remove local file %s", path)

    def delete_document(self, doc_id: str) -> bool:
        """
        Removes a document and all of its vectors/chunks from FAISS, SQLite,
        and local storage.
        """

        old_vector_ids = self.db.get_document_vector_ids(doc_id)
        if old_vector_ids:
            self.vector_store.remove_vectors(old_vector_ids)

        deleted = self.db.delete_document(doc_id)
        self._remove_local_files(doc_id)
        return deleted

    def process_document(self, file_meta: dict) -> str:
        """
        Downloads, extracts, cleans, chunks, embeds, and indexes a single
        Google Drive document.

        Returns one of: 'indexed', 'updated', 'skipped'.
        """

        doc_id = file_meta["id"]
        file_name = file_meta["name"]
        mime_type = file_meta.get("mimeType")
        modified_time = file_meta.get("modifiedTime")
        now_iso = _utc_now_iso()

        if mime_type not in SUPPORTED_MIME_TYPES:
            return "skipped"

        existing = self.db.get_document(doc_id)

        # Fast path: skip if already synced with the exact same Drive modifiedTime.
        if (
            existing is not None
            and existing.get("sync_status") == "synced"
            and modified_time
            and existing.get("modified_time") == modified_time
        ):
            return "skipped"

        local_path = download_drive_file(
            file_id=doc_id,
            file_name=file_name,
            mime_type=mime_type,
        )

        raw_text = extract_text(local_path)
        cleaned_text = clean_text(raw_text)

        if not cleaned_text:
            raise ValueError(f"Document produced empty text after cleaning: {file_name}")

        content_hash = self._compute_hash(cleaned_text)

        # Content hash check: skip re-embedding if content is identical.
        if (
            existing is not None
            and existing.get("sync_status") == "synced"
            and existing.get("content_hash") == content_hash
        ):
            return "skipped"

        chunks = chunk_document(cleaned_text)
        if not chunks:
            raise ValueError(f"Document produced no chunks: {file_name}")

        embeddings = generate_embeddings(chunks)

        # Remove previous vectors before inserting updated chunks.
        old_vector_ids = self.db.get_document_vector_ids(doc_id)
        if old_vector_ids:
            self.vector_store.remove_vectors(old_vector_ids)

        metadata = {
            "doc_id": doc_id,
            "file_name": file_name,
            "mime_type": mime_type,
            "source": "gdrive",
            "modified_time": modified_time,
            "content_hash": content_hash,
            "sync_status": "synced",
            "last_synced_at": now_iso,
        }

        vector_ids = self.db.save_document_chunks(metadata, chunks)
        self.vector_store.add_vectors(embeddings, vector_ids)

        return "updated" if existing is not None else "indexed"

    def _process_file_safely(self, file_meta: dict, counts: dict, errors: list) -> None:
        doc_id = file_meta.get("id", "unknown")
        file_name = file_meta.get("name", "unknown")
        mime_type = file_meta.get("mimeType")
        modified_time = file_meta.get("modifiedTime")

        try:
            outcome = self.process_document(file_meta)
            if outcome == "indexed":
                counts["files_indexed"] += 1
            elif outcome == "updated":
                counts["files_updated"] += 1
            else:
                counts["files_skipped"] += 1
        except Exception as exc:
            logger.exception("Failed to process document %s (%s)", file_name, doc_id)
            counts["files_failed"] += 1
            errors.append({"doc_id": doc_id, "file_name": file_name, "error": str(exc)})
            if doc_id != "unknown":
                # Remove stale vectors if an existing doc failed re-processing.
                old_ids = self.db.get_document_vector_ids(doc_id)
                if old_ids:
                    self.vector_store.remove_vectors(old_ids)
                    self.db.delete_document(doc_id)
                self.db.mark_document_failed(
                    doc_id=doc_id,
                    file_name=file_name,
                    mime_type=mime_type,
                    modified_time=modified_time,
                    last_synced_at=_utc_now_iso(),
                )

    def sync_drive(self, force_full: bool = False) -> dict:
        """
        Synchronizes Google Drive documents into SQLite and FAISS.

        Uses the Google Drive Changes API for incremental sync when a
        start_page_token is already persisted and `force_full` is False.
        On failure, preserves the previous `start_page_token` so the next sync
        can recover cleanly.
        """

        sync_state = self.db.get_sync_state()
        previous_token = sync_state.get("start_page_token")

        self.db.update_sync_state(
            last_sync_status="running",
            last_sync_error=None,
        )

        counts = {
            "files_indexed": 0,
            "files_updated": 0,
            "files_deleted": 0,
            "files_skipped": 0,
            "files_failed": 0,
        }
        errors = []
        mode = "incremental"

        try:
            if force_full or not previous_token:
                mode = "full"
                # Capture token before listing so changes during sync are not missed.
                new_token = get_changes_start_page_token()
                drive_files = list_drive_files()
                drive_ids = {f["id"] for f in drive_files}

                # Remove any indexed documents that are no longer in Drive.
                for existing_doc in self.db.get_all_documents():
                    if existing_doc["doc_id"] not in drive_ids:
                        if self.delete_document(existing_doc["doc_id"]):
                            counts["files_deleted"] += 1

                for file_meta in drive_files:
                    self._process_file_safely(file_meta, counts, errors)
            else:
                changes, new_token = list_drive_changes(previous_token)

                for change in changes:
                    file_id = change.get("fileId")
                    removed = change.get("removed", False)
                    file_meta = change.get("file") or {}
                    trashed = file_meta.get("trashed", False)

                    if removed or trashed:
                        if file_id and self.delete_document(file_id):
                            counts["files_deleted"] += 1
                        continue

                    if not file_meta or file_meta.get("mimeType") not in SUPPORTED_MIME_TYPES:
                        continue

                    self._process_file_safely(file_meta, counts, errors)

                if not new_token:
                    new_token = previous_token

            if (
                counts["files_indexed"]
                or counts["files_updated"]
                or counts["files_deleted"]
            ):
                self.vector_store.save()
            completed_at = _utc_now_iso()

            self.db.update_sync_state(
                start_page_token=new_token,
                last_sync_at=completed_at,
                last_sync_status="completed",
                last_sync_error=None,
                **counts,
            )

            return {
                "status": "completed",
                "mode": mode,
                "synced_at": completed_at,
                **counts,
                "total_documents": len(self.db.get_all_documents()),
                "total_chunks": self.db.get_total_chunks(),
                "total_vectors": self.vector_store.get_total_vectors(),
                "errors": errors,
            }

        except Exception as exc:
            logger.exception("Google Drive synchronization failed.")
            # Preserve `previous_token` for recoverable retry.
            self.db.update_sync_state(
                last_sync_at=_utc_now_iso(),
                last_sync_status="failed",
                last_sync_error=str(exc),
            )
            raise
