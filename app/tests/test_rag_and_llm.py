import httpx
import pytest

from app.database.metadata import MetadataDatabase
from app.embedding.embedder import generate_embeddings
from app.search.vector_store import FaissVectorStore
from app.services.llm import (
    OllamaClient,
    OllamaConnectionError,
    OllamaTimeoutError,
)
from app.services.rag import INSUFFICIENT_CONTEXT_ANSWER, RAGService


class FakeLLMClient:
    def __init__(self, response="Customers can request a refund within 30 days."):
        self.response = response
        self.last_prompt = None
        self.call_count = 0

    def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        self.call_count += 1
        return self.response

    async def agenerate(self, prompt: str) -> str:
        return self.generate(prompt)


def _seed_index(tmp_path):
    db = MetadataDatabase(tmp_path / "metadata.db")
    store = FaissVectorStore(dimension=384, index_path=tmp_path / "index.faiss")

    chunks = ["Our refund policy allows full refunds within 30 days of purchase."]
    embeddings = generate_embeddings(chunks)
    vector_ids = db.save_document_chunks(
        {
            "doc_id": "doc-refund",
            "file_name": "Refund_Policy.pdf",
            "mime_type": "application/pdf",
            "source": "gdrive",
        },
        chunks,
    )
    store.add_vectors(embeddings, vector_ids)
    return db, store


def test_rag_retrieval_and_grounded_answer(tmp_path):
    db, store = _seed_index(tmp_path)
    llm = FakeLLMClient()
    rag = RAGService(db=db, vector_store=store, llm_client=llm)

    result = rag.ask("What is our refund policy?")
    assert result["grounded"] is True
    assert result["sources"] == ["Refund_Policy.pdf"]
    assert result["chunks_used"] == 1
    assert "30 days" in result["answer"]
    assert "Refund_Policy.pdf" in llm.last_prompt


def test_rag_excludes_deleted_documents(tmp_path):
    db, store = _seed_index(tmp_path)
    db.delete_document("doc-refund")
    llm = FakeLLMClient()
    rag = RAGService(db=db, vector_store=store, llm_client=llm)

    result = rag.ask("What is our refund policy?")
    assert result["grounded"] is False
    assert result["sources"] == []
    assert result["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert llm.last_prompt is None


def test_rag_refuses_when_no_relevant_context(tmp_path):
    db, store = _seed_index(tmp_path)
    llm = FakeLLMClient(INSUFFICIENT_CONTEXT_ANSWER)
    rag = RAGService(db=db, vector_store=store, llm_client=llm, min_score=0.5)

    assert rag.retrieve("Who won the 1998 World Cup?", min_score=0.5) == []
    result = rag.ask("Who won the 1998 World Cup?")
    assert result["grounded"] is False
    assert result["sources"] == []
    assert result["answer"] == INSUFFICIENT_CONTEXT_ANSWER


def test_ollama_connection_and_timeout_errors(monkeypatch):
    client = OllamaClient(base_url="http://localhost:11434", model="llama3.2:3b")

    def raise_connect_error(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx.Client, "post", raise_connect_error)
    with pytest.raises(OllamaConnectionError):
        client.generate("Test prompt")

    def raise_timeout_error(*args, **kwargs):
        raise httpx.ReadTimeout("Timed out")

    monkeypatch.setattr(httpx.Client, "post", raise_timeout_error)
    with pytest.raises(OllamaTimeoutError):
        client.generate("Test prompt")


def test_rag_query_caching_and_metadata_filtering(tmp_path):
    db = MetadataDatabase(tmp_path / "metadata.db")
    store = FaissVectorStore(dimension=384, index_path=tmp_path / "index.faiss")

    c1 = ["Refund policy: full refunds within 30 days."]
    e1 = generate_embeddings(c1)
    id1 = db.save_document_chunks(
        {
            "doc_id": "doc-pdf",
            "file_name": "Refund_Policy.pdf",
            "mime_type": "application/pdf",
        },
        c1,
    )
    store.add_vectors(e1, id1)

    c2 = ["Refund policy note: contact support@highwatch.ai for refunds."]
    e2 = generate_embeddings(c2)
    id2 = db.save_document_chunks(
        {
            "doc_id": "doc-txt",
            "file_name": "Support_Notes.txt",
            "mime_type": "text/plain",
        },
        c2,
    )
    store.add_vectors(e2, id2)

    llm = FakeLLMClient()
    rag = RAGService(db=db, vector_store=store, llm_client=llm)

    # Filter to text/plain only.
    filtered = rag.ask(
        "What is the refund policy?",
        filters={"mime_type": "text/plain"},
    )
    assert filtered["sources"] == ["Support_Notes.txt"]
    assert filtered["cached"] is False
    assert llm.call_count == 1

    # Second identical call hits cache without calling LLM again.
    cached = rag.ask(
        "What is the refund policy?",
        filters={"mime_type": "text/plain"},
    )
    assert cached["cached"] is True
    assert llm.call_count == 1

    # Adding a new chunk invalidates cache automatically.
    c3 = ["Additional refund terms apply to enterprise plans."]
    e3 = generate_embeddings(c3)
    id3 = db.save_document_chunks(
        {
            "doc_id": "doc-3",
            "file_name": "Enterprise_Terms.txt",
            "mime_type": "text/plain",
        },
        c3,
    )
    store.add_vectors(e3, id3)

    after_update = rag.ask(
        "What is the refund policy?",
        filters={"mime_type": "text/plain"},
    )
    assert after_update["cached"] is False
    assert llm.call_count == 2


def test_rag_filename_scoping_and_followup_history(tmp_path):
    db = MetadataDatabase(tmp_path / "metadata.db")
    store = FaissVectorStore(dimension=384, index_path=tmp_path / "index.faiss")

    c1 = ["Resume of Santhosh: UG Student at Newton School of Technology, skills Python and JS."]
    e1 = generate_embeddings(c1)
    id1 = db.save_document_chunks(
        {
            "doc_id": "doc-res1",
            "file_name": "Resume-Santhosh Chevuri (1).pdf",
            "mime_type": "application/pdf",
        },
        c1,
    )
    store.add_vectors(e1, id1)

    c2 = ["Assignment 3 notebook: linear regression and decision tree accuracy summary."]
    e2 = generate_embeddings(c2)
    id2 = db.save_document_chunks(
        {
            "doc_id": "doc-assign",
            "file_name": "Assignmentno3.ipynb - Colab.pdf",
            "mime_type": "application/pdf",
        },
        c2,
    )
    store.add_vectors(e2, id2)

    llm = FakeLLMClient("Yes, those are all the sections listed in the resume.")
    rag = RAGService(db=db, vector_store=store, llm_client=llm)

    first = rag.ask("show me the contents in Resume-Santhosh Chevuri (1)")
    assert first["sources"] == ["Resume-Santhosh Chevuri (1).pdf"]

    followup = rag.ask(
        "thats it?",
        history=[
            {"role": "user", "content": "show me the contents in Resume-Santhosh Chevuri (1)"},
            {"role": "assistant", "content": first["answer"]},
            {"role": "user", "content": "thats it?"},
            {"role": "assistant", "content": "Yes."},
        ],
    )
    assert followup["grounded"] is True
    assert followup["sources"] == ["Resume-Santhosh Chevuri (1).pdf"]


def test_rag_clears_sources_on_llm_refusal(tmp_path):
    db = MetadataDatabase(tmp_path / "metadata.db")
    store = FaissVectorStore(dimension=384, index_path=tmp_path / "index.faiss")

    c1 = ["Project Info: Highwatch AI uses FastAPI and FAISS."]
    e1 = generate_embeddings(c1)
    id1 = db.save_document_chunks(
        {"doc_id": "doc-1", "file_name": "Project Info.txt", "mime_type": "text/plain"},
        c1,
    )
    store.add_vectors(e1, id1)

    llm = FakeLLMClient(INSUFFICIENT_CONTEXT_ANSWER)
    rag = RAGService(db=db, vector_store=store, llm_client=llm, min_score=0.0)

    res = rag.ask("What is the secret password?")
    assert res["grounded"] is False
    assert res["sources"] == []

    llm_chat = FakeLLMClient("Hey there! How can I help with your documents?")
    rag_chat = RAGService(db=db, vector_store=store, llm_client=llm_chat, min_score=0.5)
    greeting = rag_chat.ask("hiii")
    assert greeting["answer"] == "Hey there! How can I help with your documents?"
    assert greeting["sources"] == []
