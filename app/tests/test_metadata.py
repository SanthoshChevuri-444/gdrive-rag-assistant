
from app.database.metadata import MetadataDatabase


def sample_metadata():

    return {
        "doc_id": "drive_101",
        "file_name": "DBMS.pdf",
        "mime_type": "application/pdf",
        "source": "gdrive",
        "modified_time": "2026-12-30T10:00:00Z",
        "content_hash": "abc123",
        "last_synced_at": "2026-12-30T10:05:00Z"
    }


def test_database_initialization(tmp_path):

    database = MetadataDatabase(
        tmp_path / "test.db"
    )

    assert database.database_path.exists()


def test_save_document_and_chunks(tmp_path):

    database = MetadataDatabase(
        tmp_path / "test.db"
    )

    chunks = [
        "Introduction to databases.",
        "Explanation of SQL queries."
    ]

    vector_ids = database.save_document_chunks(
        sample_metadata(),
        chunks
    )

    assert len(vector_ids) == 2

    assert database.get_document("drive_101") is not None


def test_retrieve_chunks_by_vector_ids(tmp_path):

    database = MetadataDatabase(
        tmp_path / "test.db"
    )

    chunks = [
        "Introduction to databases.",
        "Explanation of SQL queries."
    ]

    vector_ids = database.save_document_chunks(
        sample_metadata(),
        chunks
    )

    results = database.get_chunks_by_vector_ids(
        vector_ids
    )

    assert len(results) == 2

    assert results[0]["chunk_text"] == chunks[0]

    assert results[0]["file_name"] == "DBMS.pdf"


def test_replace_existing_document_chunks(tmp_path):

    database = MetadataDatabase(
        tmp_path / "test.db"
    )

    database.save_document_chunks(
        sample_metadata(),
        ["Old content"]
    )

    new_ids = database.save_document_chunks(
        sample_metadata(),
        [
            "Updated content one",
            "Updated content two"
        ]
    )

    results = database.get_chunks_by_vector_ids(
        new_ids
    )

    assert len(results) == 2

    assert results[0]["chunk_text"] == "Updated content one"

    assert results[1]["chunk_text"] == "Updated content two"


def test_get_document_vector_ids(tmp_path):

    database = MetadataDatabase(
        tmp_path / "test.db"
    )

    vector_ids = database.save_document_chunks(
        sample_metadata(),
        [
            "First chunk",
            "Second chunk"
        ]
    )

    stored_ids = database.get_document_vector_ids(
        "drive_101"
    )

    assert stored_ids == vector_ids


def test_delete_document(tmp_path):

    database = MetadataDatabase(
        tmp_path / "test.db"
    )

    database.save_document_chunks(
        sample_metadata(),
        ["Some document content"]
    )

    deleted = database.delete_document(
        "drive_101"
    )

    assert deleted is True

    assert database.get_document("drive_101") is None

    assert database.get_document_vector_ids("drive_101") == []


def test_get_all_documents(tmp_path):

    database = MetadataDatabase(
        tmp_path / "test.db"
    )

    database.save_document_chunks(
        sample_metadata(),
        ["Some content"]
    )

    documents = database.get_all_documents()

    assert len(documents) == 1

    assert documents[0]["file_name"] == "DBMS.pdf"

