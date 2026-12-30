
import numpy as np
import pytest

from app.embedding.embedder import generate_embeddings


def test_empty_input():
    embeddings = generate_embeddings([])

    assert embeddings.shape == (0, 384)


def test_invalid_input_type():
    with pytest.raises(TypeError):
        generate_embeddings("Hello world")


def test_non_string_item():
    with pytest.raises(TypeError):
        generate_embeddings(["Hello", 123])


def test_empty_text():
    with pytest.raises(ValueError):
        generate_embeddings([""])


def test_embedding_generation():
    texts = [
        "What is a database?",
        "Explain database management."
    ]

    embeddings = generate_embeddings(texts)

    assert embeddings.shape == (2, 384)

    assert embeddings.dtype == np.float32

    # Every normalized vector should have a norm close to 1.
    for embedding in embeddings:
        assert np.isclose(
            np.linalg.norm(embedding),
            1.0,
            atol=1e-5
        )
