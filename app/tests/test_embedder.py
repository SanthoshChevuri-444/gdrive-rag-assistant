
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


def test_hf_api_embedding_generation(monkeypatch):
    import httpx
    from app.config import settings

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return [[3.0] + [0.0] * 383, [0.0, 4.0] + [0.0] * 382]

    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "hf_api")
    monkeypatch.setattr(settings, "HF_TOKEN", "hf_test_token")
    monkeypatch.setattr(httpx.Client, "post", lambda *args, **kwargs: FakeResponse())

    embeddings = generate_embeddings(["hello", "world"])
    assert embeddings.shape == (2, 384)
    assert embeddings.dtype == np.float32
    assert np.isclose(np.linalg.norm(embeddings[0]), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(embeddings[1]), 1.0, atol=1e-5)
