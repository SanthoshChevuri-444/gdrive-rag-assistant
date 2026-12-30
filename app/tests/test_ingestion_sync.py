import pymupdf
import pytest

from app.database.metadata import MetadataDatabase
from app.search.vector_store import FaissVectorStore
from app.services.ingestion import IngestionService


def _write_pdf(path, text):
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_full_sync_and_resilient_failure_handling(tmp_path, monkeypatch):
    db = MetadataDatabase(tmp_path / "metadata.db")
    store = FaissVectorStore(dimension=384, index_path=tmp_path / "index.faiss")
    service = IngestionService(db=db, vector_store=store)

    valid_txt = tmp_path / "refund.txt"
    valid_txt.write_text(
        "Refund Policy: Customers may request a full refund within 30 days of purchase.",
        encoding="utf-8",
    )

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not-a-valid-pdf")

    large_txt = tmp_path / "handbook.txt"
    large_txt.write_text(
        "\n\n".join(
            [f"Section {i}: Highwatch AI security and compliance guidelines." for i in range(40)]
        ),
        encoding="utf-8",
    )

    drive_files = [
        {
            "id": "doc-1",
            "name": "refund.txt",
            "mimeType": "text/plain",
            "modifiedTime": "2026-01-01T10:00:00Z",
        },
        {
            "id": "doc-bad",
            "name": "corrupt.pdf",
            "mimeType": "application/pdf",
            "modifiedTime": "2026-01-01T10:00:00Z",
        },
        {
            "id": "doc-large",
            "name": "handbook.txt",
            "mimeType": "text/plain",
            "modifiedTime": "2026-01-01T10:00:00Z",
        },
    ]

    path_map = {
        "doc-1": str(valid_txt),
        "doc-bad": str(corrupt_pdf),
        "doc-large": str(large_txt),
    }

    monkeypatch.setattr(
        "app.services.ingestion.get_changes_start_page_token", lambda: "token-1"
    )
    monkeypatch.setattr("app.services.ingestion.list_drive_files", lambda: drive_files)
    monkeypatch.setattr(
        "app.services.ingestion.download_drive_file",
        lambda file_id, file_name, mime_type: path_map[file_id],
    )

    result = service.sync_drive()

    assert result["mode"] == "full"
    assert result["status"] == "completed"
    assert result["files_indexed"] == 2
    assert result["files_failed"] == 1
    assert result["total_vectors"] >= 2
    assert db.get_sync_state()["start_page_token"] == "token-1"
    assert db.get_document("doc-bad")["sync_status"] == "failed"
    assert db.get_document("doc-1")["sync_status"] == "synced"


def test_incremental_sync_new_update_delete_skip_and_failure(tmp_path, monkeypatch):
    db = MetadataDatabase(tmp_path / "metadata.db")
    store = FaissVectorStore(dimension=384, index_path=tmp_path / "index.faiss")
    service = IngestionService(db=db, vector_store=store)

    doc1_v1 = tmp_path / "doc1_v1.txt"
    doc1_v1.write_text("Initial policy: 14 days return window.", encoding="utf-8")
    doc2 = tmp_path / "doc2.txt"
    doc2.write_text("Data retention policy is 5 years.", encoding="utf-8")

    monkeypatch.setattr(
        "app.services.ingestion.get_changes_start_page_token", lambda: "token-1"
    )
    monkeypatch.setattr(
        "app.services.ingestion.list_drive_files",
        lambda: [
            {
                "id": "doc-1",
                "name": "policy.txt",
                "mimeType": "text/plain",
                "modifiedTime": "2026-01-01T00:00:00Z",
            },
            {
                "id": "doc-2",
                "name": "retention.txt",
                "mimeType": "text/plain",
                "modifiedTime": "2026-01-01T00:00:00Z",
            },
        ],
    )
    files_on_disk = {"doc-1": str(doc1_v1), "doc-2": str(doc2)}
    monkeypatch.setattr(
        "app.services.ingestion.download_drive_file",
        lambda file_id, file_name, mime_type: files_on_disk[file_id],
    )

    first_sync = service.sync_drive()
    assert first_sync["files_indexed"] == 2
    old_doc1_vectors = db.get_document_vector_ids("doc-1")
    assert len(old_doc1_vectors) == 1

    # Incremental sync: update doc-1, skip doc-2 (same content/time), delete doc-2? No:
    # Let's update doc-1, add doc-3, delete doc-2, and skip doc-4? Let's test all in one pass.
    doc1_v2 = tmp_path / "doc1_v2.txt"
    doc1_v2.write_text("Updated policy: 30 days return window.", encoding="utf-8")
    doc3 = tmp_path / "doc3.pdf"
    _write_pdf(doc3, "Onboarding SOP: Complete security training in week one.")

    files_on_disk["doc-1"] = str(doc1_v2)
    files_on_disk["doc-3"] = str(doc3)

    changes = [
        {
            "fileId": "doc-1",
            "removed": False,
            "file": {
                "id": "doc-1",
                "name": "policy.txt",
                "mimeType": "text/plain",
                "modifiedTime": "2026-01-02T00:00:00Z",
                "trashed": False,
            },
        },
        {
            "fileId": "doc-2",
            "removed": True,
            "file": None,
        },
        {
            "fileId": "doc-3",
            "removed": False,
            "file": {
                "id": "doc-3",
                "name": "onboarding.pdf",
                "mimeType": "application/pdf",
                "modifiedTime": "2026-01-02T00:00:00Z",
                "trashed": False,
            },
        },
    ]

    monkeypatch.setattr(
        "app.services.ingestion.list_drive_changes",
        lambda token: (changes, "token-2"),
    )

    inc_result = service.sync_drive()
    assert inc_result["mode"] == "incremental"
    assert inc_result["files_updated"] == 1
    assert inc_result["files_deleted"] == 1
    assert inc_result["files_indexed"] == 1
    assert db.get_document("doc-2") is None
    assert db.get_document("doc-3") is not None
    assert db.get_sync_state()["start_page_token"] == "token-2"

    # Unchanged file in next change event should be skipped.
    monkeypatch.setattr(
        "app.services.ingestion.list_drive_changes",
        lambda token: (
            [
                {
                    "fileId": "doc-1",
                    "removed": False,
                    "file": {
                        "id": "doc-1",
                        "name": "policy.txt",
                        "mimeType": "text/plain",
                        "modifiedTime": "2026-01-02T00:00:00Z",
                        "trashed": False,
                    },
                }
            ],
            "token-3",
        ),
    )
    skip_result = service.sync_drive()
    assert skip_result["files_skipped"] == 1
    assert db.get_sync_state()["start_page_token"] == "token-3"

    # Sync failure must preserve token-3 for recovery.
    def failing_changes(token):
        raise RuntimeError("Drive API permission denied")

    monkeypatch.setattr("app.services.ingestion.list_drive_changes", failing_changes)
    with pytest.raises(RuntimeError, match="permission denied"):
        service.sync_drive()

    state_after_fail = db.get_sync_state()
    assert state_after_fail["last_sync_status"] == "failed"
    assert state_after_fail["start_page_token"] == "token-3"
