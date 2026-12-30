
from pathlib import Path

import faiss
import numpy as np

from app.config import settings


class FaissVectorStore:
    """
    Manages vector storage and similarity search using FAISS.

    FAISS stores:
    - Numerical embeddings
    - Unique integer IDs for each embedding

    SQLite will separately store:
    - Chunk text
    - Document ID
    - File name
    - Other metadata
    """

    def __init__(
        self,
        dimension=384,
        index_path=None
    ):

        self.dimension = dimension

        if index_path is None:
            index_path = settings.VECTOR_DB_PATH

        self.index_path = Path(index_path)

        self.index_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Load an existing FAISS index if available.
        if self.index_path.exists():

            self.index = faiss.read_index(
                str(self.index_path)
            )

            if self.index.d != self.dimension:
                raise ValueError(
                    "Stored FAISS index dimension does not "
                    "match the configured embedding dimension."
                )

        else:

            # Inner product works as cosine similarity
            # because our embeddings are normalized.
            base_index = faiss.IndexFlatIP(
                self.dimension
            )

            # IndexIDMap2 allows us to associate each vector
            # with our own unique integer ID.
            self.index = faiss.IndexIDMap2(
                base_index
            )

    def add_vectors(self, embeddings, vector_ids):
        """
        Adds embeddings with their corresponding unique IDs.
        """

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        vector_ids = np.asarray(
            vector_ids,
            dtype=np.int64
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a two-dimensional array."
            )

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                "Embedding dimension does not match FAISS index."
            )

        if len(embeddings) != len(vector_ids):
            raise ValueError(
                "Number of embeddings and IDs must match."
            )

        if len(np.unique(vector_ids)) != len(vector_ids):
            raise ValueError(
                "Vector IDs must be unique within the input."
            )

        if len(vector_ids) == 0:
            return

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embeddings contain invalid numerical values."
            )

        # Add vectors with their corresponding IDs.
        self.index.add_with_ids(
            embeddings,
            vector_ids
        )

    def search(self, query_embedding, top_k=None):
        """
        Finds the most similar stored vectors.

        Returns:
            List of (vector_id, similarity_score) tuples.
        """

        if top_k is None:
            top_k = settings.TOP_K

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.ndim != 2:
            raise ValueError(
                "Query embedding must be a vector or a "
                "two-dimensional array."
            )

        if query_embedding.shape != (1, self.dimension):
            raise ValueError(
                "Query embedding has an incorrect dimension."
            )

        if not np.isfinite(query_embedding).all():
            raise ValueError(
                "Query embedding contains invalid values."
            )

        if self.index.ntotal == 0:
            return []

        actual_k = min(
            top_k,
            self.index.ntotal
        )

        scores, ids = self.index.search(
            query_embedding,
            actual_k
        )

        results = []

        for vector_id, score in zip(
            ids[0],
            scores[0]
        ):

            # FAISS uses -1 when no result is available.
            if vector_id == -1:
                continue

            results.append(
                (
                    int(vector_id),
                    float(score)
                )
            )

        return results

    def remove_vectors(self, vector_ids):
        """
        Removes vectors using their unique IDs.
        """

        vector_ids = np.asarray(
            vector_ids,
            dtype=np.int64
        )

        if vector_ids.ndim != 1:
            raise ValueError(
                "Vector IDs must be a one-dimensional array."
            )

        if len(vector_ids) == 0:
            return 0

        removed_count = self.index.remove_ids(
            vector_ids
        )

        return int(removed_count)

    def save(self):
        """
        Persists the FAISS index to disk.
        """

        temporary_path = self.index_path.with_name(
            self.index_path.name + ".tmp"
        )

        faiss.write_index(
            self.index,
            str(temporary_path)
        )

        temporary_path.replace(
            self.index_path
        )

    def get_total_vectors(self):
        """
        Returns the number of vectors currently stored.
        """

        return self.index.ntotal
