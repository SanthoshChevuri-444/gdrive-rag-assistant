
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # Application settings
    APP_NAME: str = "Highwatch AI"
    APP_ENV: str = "development"
    DEBUG: bool = True

    # Server settings
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    FRONTEND_URL: str = "http://localhost:5173"

    # LLM settings
    LLM_PROVIDER: str = "ollama"  # "ollama" or "openai_compatible" (Groq, OpenAI, OpenRouter)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2:3b"
    LLM_BASE_URL: str = "https://api.groq.com/openai/v1"
    LLM_MODEL: str = "llama-3.1-8b-instant"
    LLM_API_KEY: str = ""

    # Embedding settings
    EMBEDDING_PROVIDER: str = "local"  # "local" (SentenceTransformers) or "hf_api" (lightweight for Render)
    EMBEDDING_MODEL: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    HF_TOKEN: str = ""

    # Storage settings
    VECTOR_DB_PATH: str = "data/faiss_index/index.faiss"
    DATABASE_PATH: str = "data/metadata.db"
    DOCUMENT_STORAGE_PATH: str = "data/documents"

    # RAG settings
    TOP_K: int = 5
    CHUNK_SIZE: int = 1500
    CHUNK_OVERLAP: int = 200
    AUTO_SYNC_INTERVAL_SECONDS: int = 10

    # Google Drive settings
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    GOOGLE_REDIRECT_URI: str = "http://localhost:8000/auth/callback"
    GOOGLE_TOKEN_PATH: str = "data/token.json"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()


# Create required storage directories
Path(settings.DOCUMENT_STORAGE_PATH).mkdir(
    parents=True,
    exist_ok=True
)

Path(settings.VECTOR_DB_PATH).parent.mkdir(
    parents=True,
    exist_ok=True
)

Path(settings.DATABASE_PATH).parent.mkdir(
    parents=True,
    exist_ok=True
)
