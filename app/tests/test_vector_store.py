
import numpy as np
import pytest

from app.search.vector_store import FaissVectorStore


def test_add_and_count_vectors(tmp_path):

    store = FaissVectorStore(
        dimension=3,
        index_path=tmp_path / "test.faiss"
    )

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ],
        dtype=np.float32
    )

    vector_ids = [101, 102]

    store.add_vectors(
        embeddings,
        vector_ids
    )

    assert store.get_total_vectors() == 2


def test_similarity_search(tmp_path):

    store = FaissVectorStore(
        dimension=3,
        index_path=tmp_path / "test.faiss"
    )

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ],
        dtype=np.float32
    )

    store.add_vectors(
        embeddings,
        [101, 102, 103]
    )

    query = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float32
    )

    results = store.search(
        query,
        top_k=2
    )

    assert len(results) == 2

    assert results[0][0] == 101

    assert results[0][1] == pytest.approx(1.0)


def test_remove_vectors(tmp_path):

    store = FaissVectorStore(
        dimension=3,
        index_path=tmp_path / "test.faiss"
    )

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ],
        dtype=np.float32
    )

    store.add_vectors(
        embeddings,
        [101, 102]
    )

    removed = store.remove_vectors([101])

    assert removed == 1

    assert store.get_total_vectors() == 1


def test_save_and_reload(tmp_path):

    index_path = tmp_path / "test.faiss"

    store = FaissVectorStore(
        dimension=3,
        index_path=index_path
    )

    embeddings = np.array(
        [[1.0, 0.0, 0.0]],
        dtype=np.float32
    )

    store.add_vectors(
        embeddings,
        [101]
    )

    store.save()

    loaded_store = FaissVectorStore(
        dimension=3,
        index_path=index_path
    )

    assert loaded_store.get_total_vectors() == 1


def test_dimension_mismatch(tmp_path):

    store = FaissVectorStore(
        dimension=3,
        index_path=tmp_path / "test.faiss"
    )

    embeddings = np.array(
        [[1.0, 0.0]],
        dtype=np.float32
    )

    with pytest.raises(ValueError):
        store.add_vectors(
            embeddings,
            [101]
        )


def test_empty_search(tmp_path):

    store = FaissVectorStore(
        dimension=3,
        index_path=tmp_path / "test.faiss"
    )

    query = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float32
    )

    results = store.search(query)

    assert results == []
