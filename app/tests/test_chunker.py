
import pytest

from app.processing.chunker import chunk_document


def test_empty_document():
    chunks = chunk_document("")

    assert chunks == []


def test_single_small_paragraph():
    text = "Python is used for artificial intelligence."

    chunks = chunk_document(
        text,
        chunk_size=100,
        chunk_overlap=20
    )

    assert len(chunks) == 1
    assert chunks[0] == text


def test_multiple_paragraphs():
    text = (
        "First paragraph about databases.\n\n"
        "Second paragraph about SQL.\n\n"
        "Third paragraph about normalization."
    )

    chunks = chunk_document(
        text,
        chunk_size=150,
        chunk_overlap=20
    )

    assert len(chunks) >= 1

    for chunk in chunks:
        assert len(chunk) <= 150


def test_long_paragraph():
    text = " ".join(["Python programming"] * 200)

    chunks = chunk_document(
        text,
        chunk_size=100,
        chunk_overlap=20
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk) <= 100


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_document(
            "Some text",
            chunk_size=0,
            chunk_overlap=0
        )


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_document(
            "Some text",
            chunk_size=100,
            chunk_overlap=100
        )


def test_non_string_input():
    with pytest.raises(TypeError):
        chunk_document(123)
