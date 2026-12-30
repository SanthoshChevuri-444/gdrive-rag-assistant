from functools import lru_cache

from app.database.metadata import MetadataDatabase
from app.search.vector_store import FaissVectorStore
from app.services.ingestion import IngestionService
from app.services.llm import OllamaClient
from app.services.rag import RAGService


@lru_cache(maxsize=1)
def get_metadata_db() -> MetadataDatabase:
    return MetadataDatabase()


@lru_cache(maxsize=1)
def get_vector_store() -> FaissVectorStore:
    return FaissVectorStore()


@lru_cache(maxsize=1)
def get_ollama_client() -> OllamaClient:
    return OllamaClient()


@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    return IngestionService(
        db=get_metadata_db(),
        vector_store=get_vector_store(),
    )


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    return RAGService(
        db=get_metadata_db(),
        vector_store=get_vector_store(),
        llm_client=get_ollama_client(),
    )
