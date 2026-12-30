import logging

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.api.dependencies import (
    get_ingestion_service,
    get_metadata_db,
    get_rag_service,
    get_vector_store,
)
from app.connectors.google_drive import get_connected_user_info, is_drive_connected
from app.database.metadata import MetadataDatabase
from app.search.vector_store import FaissVectorStore
from app.services.ingestion import IngestionService
from app.services.llm import (
    OllamaConnectionError,
    OllamaError,
    OllamaTimeoutError,
)
from app.services.rag import RAGService

router = APIRouter()
logger = logging.getLogger(__name__)


class SyncRequest(BaseModel):
    force_full: bool = False
    background: bool = False


class AskFilters(BaseModel):
    doc_ids: list[str] | None = None
    file_name: str | None = None
    mime_type: str | None = None


class ChatMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: AskFilters | None = None
    history: list[ChatMessage] | None = None

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be empty or whitespace.")
        return stripped


def _run_background_sync(ingestion_service: IngestionService, force_full: bool) -> None:
    try:
        ingestion_service.sync_drive(force_full=force_full)
    except Exception:
        logger.exception("Background Google Drive synchronization failed.")


@router.post("/sync-drive")
def sync_google_drive(
    background_tasks: BackgroundTasks,
    payload: SyncRequest | None = Body(default=None),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
):
    """
    Triggers full or incremental Google Drive synchronization.
    When `background=true`, schedules the job asynchronously and returns 202.
    """

    force_full = payload.force_full if payload is not None else False
    background = payload.background if payload is not None else False

    if background:
        if not is_drive_connected():
            raise HTTPException(
                status_code=401,
                detail="Google Drive is not connected. Please authenticate first.",
            )
        ingestion_service.db.update_sync_state(
            last_sync_status="running",
            last_sync_error=None,
        )
        background_tasks.add_task(_run_background_sync, ingestion_service, force_full)
        return JSONResponse(
            status_code=202,
            content={
                "status": "running",
                "mode": "full" if force_full else "incremental",
                "message": "Google Drive synchronization started in background.",
            },
        )

    try:
        return ingestion_service.sync_drive(force_full=force_full)
    except RuntimeError as error:
        raise HTTPException(status_code=401, detail=str(error))
    except Exception as error:
        logger.exception("Drive synchronization failed.")
        raise HTTPException(
            status_code=502,
            detail=f"Google Drive synchronization failed: {error}",
        )


@router.post("/ask")
async def ask_question(
    payload: AskRequest,
    rag_service: RAGService = Depends(get_rag_service),
):
    """
    Answers a user question grounded in indexed Google Drive documents,
    with optional metadata filtering and response caching.
    """

    filters_dict = (
        payload.filters.model_dump(exclude_none=True)
        if payload.filters is not None
        else None
    )

    history_list = (
        [m.model_dump() for m in payload.history]
        if payload.history is not None
        else None
    )

    try:
        return await rag_service.aask(
            query=payload.query,
            top_k=payload.top_k,
            filters=filters_dict or None,
            history=history_list,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except (OllamaConnectionError, OllamaTimeoutError) as error:
        raise HTTPException(status_code=503, detail=str(error))
    except OllamaError as error:
        raise HTTPException(status_code=502, detail=str(error))
    except Exception:
        logger.exception("Failed to process RAG query.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while generating the answer.",
        )


@router.get("/documents")
def list_indexed_documents(
    db: MetadataDatabase = Depends(get_metadata_db),
):
    """
    Lists all indexed documents and their chunk counts.
    """

    documents = db.get_documents_with_chunk_counts()
    return {
        "total_documents": len(documents),
        "documents": documents,
    }


@router.get("/sync-status")
def get_sync_status(
    db: MetadataDatabase = Depends(get_metadata_db),
    vector_store: FaissVectorStore = Depends(get_vector_store),
):
    """
    Returns current Google Drive synchronization status and index metrics.
    """

    sync_state = db.get_sync_state()
    documents = db.get_all_documents()
    connected = is_drive_connected()
    user_info = get_connected_user_info() if connected else None

    return {
        "drive_connected": connected,
        "drive_email": user_info.get("email") if user_info else None,
        "status": sync_state.get("last_sync_status", "idle"),
        "last_sync_at": sync_state.get("last_sync_at"),
        "has_checkpoint": bool(sync_state.get("start_page_token")),
        "last_error": sync_state.get("last_sync_error"),
        "files_indexed": sync_state.get("files_indexed", 0),
        "files_updated": sync_state.get("files_updated", 0),
        "files_deleted": sync_state.get("files_deleted", 0),
        "files_skipped": sync_state.get("files_skipped", 0),
        "files_failed": sync_state.get("files_failed", 0),
        "total_documents": len(documents),
        "total_chunks": db.get_total_chunks(),
        "total_vectors": vector_store.get_total_vectors(),
    }
