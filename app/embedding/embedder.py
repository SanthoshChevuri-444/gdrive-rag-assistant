
import numpy as np

from sentence_transformers import SentenceTransformer

from app.config import settings


# Keep one model instance for the entire application.
# Loading the model for every request would be inefficient.
_embedding_model = None


def get_embedding_model():
    """
    Loads the embedding model only when it is first needed.

    Subsequent calls reuse the already-loaded model.
    """

    global _embedding_model

    if _embedding_model is None:

        _embedding_model = SentenceTransformer(
            settings.EMBEDDING_MODEL
        )

    return _embedding_model


def generate_embeddings(texts):
    """
    Converts a list of text chunks into numerical vectors.

    Each text receives a 384-dimensional embedding
    when using all-MiniLM-L6-v2.
    """

    if not isinstance(texts, list):
        raise TypeError("Input must be a list of strings.")

    if not texts:
        return np.empty(
            (0, 384),
            dtype=np.float32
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

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(
        embeddings,
        dtype=np.float32
    )


def get_embedding_dimension():
    """
    Returns the number of dimensions produced by the model.
    """

    model = get_embedding_model()

    return model.get_sentence_embedding_dimension()
