from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_ingestion_service,
    get_metadata_db,
    get_rag_service,
    get_vector_store,
)
from app.database.metadata import MetadataDatabase
from app.embedding.embedder import generate_embeddings
from app.main import app
from app.search.vector_store import FaissVectorStore
from app.services.ingestion import IngestionService
from app.services.llm import OllamaConnectionError
from app.services.rag import RAGService


class MockLLM:
    def generate(self, prompt: str) -> str:
        return "Compliance audits are conducted annually."


class FailingLLM:
    def generate(self, prompt: str) -> str:
        raise OllamaConnectionError("Ollama is not running.")


def _setup_overrides(tmp_path, llm=None):
    db = MetadataDatabase(tmp_path / "api_test.db")
    store = FaissVectorStore(dimension=384, index_path=tmp_path / "api_test.faiss")
    ingestion = IngestionService(db=db, vector_store=store)
    rag = RAGService(db=db, vector_store=store, llm_client=llm or MockLLM())

    app.dependency_overrides[get_metadata_db] = lambda: db
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_ingestion_service] = lambda: ingestion
    app.dependency_overrides[get_rag_service] = lambda: rag
    return db, store


def test_health_documents_and_sync_status_endpoints(tmp_path):
    db, store = _setup_overrides(tmp_path)
    try:
        client = TestClient(app)

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "Healthy"

        docs = client.get("/documents")
        assert docs.status_code == 200
        assert docs.json()["total_documents"] == 0

        status = client.get("/sync-status")
        assert status.status_code == 200
        assert status.json()["status"] == "idle"
        assert status.json()["total_vectors"] == 0
    finally:
        app.dependency_overrides.clear()


def test_ask_endpoint_validation_grounded_and_ollama_error(tmp_path):
    db, store = _setup_overrides(tmp_path)
    try:
        chunks = ["Compliance audits are conducted annually across all teams."]
        embeddings = generate_embeddings(chunks)
        ids = db.save_document_chunks(
            {"doc_id": "doc-comp", "file_name": "Compliance.docx"},
            chunks,
        )
        store.add_vectors(embeddings, ids)

        client = TestClient(app)

        bad_req = client.post("/ask", json={"query": "   "})
        assert bad_req.status_code == 422

        ok_req = client.post("/ask", json={"query": "How often are compliance audits conducted?"})
        assert ok_req.status_code == 200
        data = ok_req.json()
        assert "annually" in data["answer"]
        assert data["sources"] == ["Compliance.docx"]

        # Simulate Ollama unavailable -> 503.
        app.dependency_overrides[get_rag_service] = lambda: RAGService(
            db=db, vector_store=store, llm_client=FailingLLM()
        )
        err_req = client.post("/ask", json={"query": "How often are compliance audits conducted?"})
        assert err_req.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_sync_drive_endpoint_requires_auth_when_disconnected(tmp_path, monkeypatch):
    _setup_overrides(tmp_path)
    try:
        monkeypatch.setattr(
            "app.connectors.google_drive.load_credentials", lambda: None
        )
        client = TestClient(app)
        res = client.post("/sync-drive")
        assert res.status_code == 401
    finally:
        app.dependency_overrides.clear()


def test_auth_status_returns_connected_email(monkeypatch):
    monkeypatch.setattr("app.api.drive_routes.is_drive_connected", lambda: True)
    monkeypatch.setattr(
        "app.api.drive_routes.get_connected_user_info",
        lambda: {"email": "alice@gmail.com", "name": "Alice"},
    )
    client = TestClient(app)
    res = client.get("/auth/status")
    assert res.status_code == 200
    assert res.json() == {
        "connected": True,
        "email": "alice@gmail.com",
        "name": "Alice",
    }


def test_background_sync_endpoint_returns_202(tmp_path, monkeypatch):
    _setup_overrides(tmp_path)
    try:
        monkeypatch.setattr("app.api.rag_routes.is_drive_connected", lambda: True)
        called = {"count": 0}

        def fake_sync(force_full=False):
            called["count"] += 1
            return {"status": "completed"}

        monkeypatch.setattr(
            app.dependency_overrides[get_ingestion_service](),
            "sync_drive",
            fake_sync,
        )

        client = TestClient(app)
        res = client.post("/sync-drive", json={"background": True})
        assert res.status_code == 202
        assert res.json()["status"] == "running"
        assert called["count"] == 1
    finally:
        app.dependency_overrides.clear()


def test_auth_callback_triggers_auto_sync_and_redirects(tmp_path, monkeypatch):
    _setup_overrides(tmp_path)
    try:
        from app.api import drive_routes

        drive_routes.oauth_states["state-123"] = {
            "created_at": 10**12,
            "code_verifier": "verifier-xyz",
        }

        class FakeCreds:
            valid = True

        monkeypatch.setattr(
            "app.api.drive_routes.exchange_code_for_tokens",
            lambda code, state, code_verifier: FakeCreds(),
        )

        sync_calls = []
        monkeypatch.setattr(
            app.dependency_overrides[get_ingestion_service](),
            "sync_drive",
            lambda force_full=False: sync_calls.append(force_full) or {"status": "completed"},
        )

        client = TestClient(app)
        res = client.get(
            "/auth/callback?code=abc&state=state-123",
            follow_redirects=False,
        )
        assert res.status_code == 302
        assert "/sources?connected=true" in res.headers["location"]
        assert sync_calls == [True]
    finally:
        app.dependency_overrides.clear()
