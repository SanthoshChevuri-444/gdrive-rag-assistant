import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.dependencies import get_ingestion_service
from app.api.drive_routes import router as drive_router
from app.api.rag_routes import router as rag_router
from app.config import settings
from app.connectors.google_drive import is_drive_connected

logger = logging.getLogger(__name__)


async def _auto_sync_loop():
    """
    Periodically runs incremental Google Drive sync in a worker thread
    whenever Drive is connected and no sync is currently running.
    """

    interval = settings.AUTO_SYNC_INTERVAL_SECONDS
    if interval <= 0:
        return

    while True:
        await asyncio.sleep(interval)
        try:
            if not is_drive_connected():
                continue

            ingestion_service = get_ingestion_service()
            sync_state = ingestion_service.db.get_sync_state()

            if sync_state.get("last_sync_status") == "running":
                continue
            if not sync_state.get("start_page_token"):
                continue

            await asyncio.to_thread(ingestion_service.sync_drive, False)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Scheduled automatic Drive sync failed.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_auto_sync_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered knowledge assistant using Google Drive and RAG.",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = list(
    {
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        settings.FRONTEND_URL.rstrip("/"),
    }
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(drive_router)
app.include_router(rag_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to Highwatch AI",
        "status": "Running",
    }


@app.get("/health")
def health_check():
    active_llm = (
        settings.LLM_MODEL
        if settings.LLM_PROVIDER == "openai_compatible"
        else settings.OLLAMA_MODEL
    )
    return {
        "status": "Healthy",
        "application": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "llm_provider": settings.LLM_PROVIDER,
        "llm": active_llm,
        "embedding_model": settings.EMBEDDING_MODEL,
    }
