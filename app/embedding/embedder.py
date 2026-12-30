import httpx
import numpy as np

from app.config import settings

# Keep one model instance for the entire application.
# Loading the model for every request would be inefficient.
_embedding_model = None
_fastembed_model = None


def get_embedding_model():
    """
    Loads the SentenceTransformer model lazily only when EMBEDDING_PROVIDER='local'.
    """

    global _embedding_model

    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer

        _embedding_model = SentenceTransformer(
            settings.EMBEDDING_MODEL
        )

    return _embedding_model


def get_fastembed_model():
    """
    Loads a lightweight 384-dim ONNX embedding model via fastembed
    (no PyTorch required, fits in Render 512MB RAM).
    """

    global _fastembed_model

    if _fastembed_model is None:
        from fastembed import TextEmbedding

        _fastembed_model = TextEmbedding(
            model_name="BAAI/bge-small-en-v1.5"
        )

    return _fastembed_model


def _generate_fastembed_embeddings(texts: list[str]) -> np.ndarray:
    model = get_fastembed_model()
    embeddings = np.asarray(list(model.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (embeddings / norms).astype(np.float32)


def _generate_hf_api_embeddings(texts: list[str]) -> np.ndarray:
    """
    Generates normalized 384-dim embeddings via Hugging Face Inference API
    so cloud deployments (e.g. Render 512MB) do not need PyTorch installed.
    """

    if not settings.HF_TOKEN:
        raise RuntimeError(
            "HF_TOKEN is required when EMBEDDING_PROVIDER='hf_api'."
        )

    url = (
        f"https://router.huggingface.co/hf-inference/models/"
        f"{settings.EMBEDDING_MODEL}/pipeline/feature-extraction"
    )
    headers = {
        "Authorization": f"Bearer {settings.HF_TOKEN}",
        "Content-Type": "application/json",
    }

    all_vectors = []
    batch_size = 32
    with httpx.Client(timeout=60.0) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = client.post(
                url,
                headers=headers,
                json={"inputs": batch, "options": {"wait_for_model": True}},
            )
            response.raise_for_status()
            arr = np.asarray(response.json(), dtype=np.float32)
            # Some endpoints return token-level embeddings (batch, tokens, dim); mean-pool if 3D.
            if arr.ndim == 3:
                arr = arr.mean(axis=1)
            all_vectors.append(arr)

    embeddings = np.vstack(all_vectors).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (embeddings / norms).astype(np.float32)


def generate_embeddings(texts):
    """
    Converts a list of text chunks into normalized numerical vectors.
    """

    if not isinstance(texts, list):
        raise TypeError("Input must be a list of strings.")

    if not texts:
        return np.empty(
            (0, 384),
            dtype=np.float32,
        )

    for text in texts:
        if not isinstance(text, str):
            raise TypeError(
                "Every item in the input list must be a string."
            )

        if not text.strip():
            raise ValueError(
                "Empty text cannot be converted into an embedding."
            )

    provider = settings.EMBEDDING_PROVIDER.lower()
    if provider == "fastembed":
        return _generate_fastembed_embeddings(texts)
    if provider == "hf_api":
        return _generate_hf_api_embeddings(texts)

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return np.asarray(
        embeddings,
        dtype=np.float32,
    )


def get_embedding_dimension():
    """
    Returns the number of dimensions produced by the model.
    """

    if settings.EMBEDDING_PROVIDER.lower() in {"hf_api", "fastembed"}:
        return 384

    model = get_embedding_model()
    return model.get_sentence_embedding_dimension()
