import time
from collections import OrderedDict

from app.config import settings
from app.database.metadata import MetadataDatabase
from app.embedding.embedder import generate_embeddings
from app.search.vector_store import FaissVectorStore
from app.services.llm import OllamaClient

INSUFFICIENT_CONTEXT_ANSWER = (
    "I could not find enough relevant information in the indexed "
    "Google Drive documents to answer your question."
)

DEFAULT_MIN_SCORE = 0.25
DEFAULT_CACHE_TTL_SECONDS = 300
DEFAULT_CACHE_MAX_SIZE = 128


class RAGService:
    """
    Retrieval-Augmented Generation service with metadata filtering,
    query/answer caching, and sync/async Ollama generation.
    """

    def __init__(
        self,
        db: MetadataDatabase | None = None,
        vector_store: FaissVectorStore | None = None,
        llm_client: OllamaClient | None = None,
        min_score: float = DEFAULT_MIN_SCORE,
        cache_ttl: int = DEFAULT_CACHE_TTL_SECONDS,
        cache_max_size: int = DEFAULT_CACHE_MAX_SIZE,
    ):
        self.db = db or MetadataDatabase()
        self.vector_store = vector_store or FaissVectorStore()
        self.llm_client = llm_client or OllamaClient()
        self.min_score = min_score
        self.cache_ttl = cache_ttl
        self.cache_max_size = cache_max_size
        self._cache: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()

    def _make_cache_key(
        self,
        query: str,
        top_k: int | None,
        filters: dict | None,
        history: list[dict] | None = None,
    ) -> tuple:
        sync_state = self.db.get_sync_state()
        index_version = (
            sync_state.get("last_sync_at"),
            self.vector_store.get_total_vectors(),
            self.db.get_total_chunks(),
        )
        normalized_filters = tuple(
            (k, tuple(v) if isinstance(v, list) else v)
            for k, v in sorted((filters or {}).items())
        )
        normalized_history = tuple(
            (m.get("role"), m.get("content", "")[:200])
            for m in (history or [])[-4:]
        )
        return (
            query.strip().lower(),
            top_k,
            normalized_filters,
            normalized_history,
            index_version,
        )

    def _get_cached_answer(self, cache_key: tuple) -> dict | None:
        entry = self._cache.get(cache_key)
        if entry is None:
            return None
        cached_at, payload = entry
        if time.monotonic() - cached_at > self.cache_ttl:
            self._cache.pop(cache_key, None)
            return None
        self._cache.move_to_end(cache_key)
        result = dict(payload)
        result["cached"] = True
        return result

    def _store_cached_answer(self, cache_key: tuple, payload: dict) -> None:
        if self.cache_max_size <= 0:
            return
        self._cache[cache_key] = (time.monotonic(), dict(payload))
        self._cache.move_to_end(cache_key)
        while len(self._cache) > self.cache_max_size:
            self._cache.popitem(last=False)

    def _detect_mentioned_doc_ids(self, text: str) -> list[str]:
        """
        Detects if the user's query explicitly mentions any indexed file name.
        """

        lowered = text.lower()
        matches = []
        for doc in self.db.get_all_documents():
            if doc.get("sync_status") != "synced":
                continue
            file_name = (doc.get("file_name") or "").strip()
            if not file_name:
                continue
            stem = file_name.rsplit(".", 1)[0].lower()
            if file_name.lower() in lowered or (len(stem) >= 4 and stem in lowered):
                matches.append((len(file_name), doc["doc_id"]))

        if not matches:
            return []
        # Prefer the longest/most specific filename match.
        matches.sort(reverse=True)
        top_len = matches[0][0]
        return [doc_id for length, doc_id in matches if length == top_len]

    def _build_retrieval_query(self, query: str, history: list[dict] | None) -> str:
        """
        Combines short follow-up queries with the previous relevant user
        question (or mentioned document) so FAISS retrieves relevant chunks
        in multi-turn conversations.
        """

        stripped = query.strip()
        if not history:
            return stripped

        if self._detect_mentioned_doc_ids(stripped):
            return stripped

        if len(stripped.split()) <= 5:
            # Prefer a previous user message that explicitly named a document.
            for msg in reversed(history):
                content = (msg.get("content") or "").strip()
                if msg.get("role") == "user" and content and self._detect_mentioned_doc_ids(content):
                    return f"{content} {stripped}"
            for msg in reversed(history):
                content = (msg.get("content") or "").strip()
                if (
                    msg.get("role") == "user"
                    and content
                    and content.lower() != stripped.lower()
                    and len(content.split()) > 2
                ):
                    return f"{content} {stripped}"
            for msg in reversed(history):
                content = (msg.get("content") or "").strip()
                if msg.get("role") == "user" and content and content.lower() != stripped.lower():
                    return f"{content} {stripped}"
        return stripped

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
        filters: dict | None = None,
        history: list[dict] | None = None,
    ) -> list[dict]:
        """
        Embeds the user query, searches FAISS, and retrieves matching
        synced chunks from SQLite with optional metadata filtering.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if top_k is None:
            top_k = settings.TOP_K

        threshold = self.min_score if min_score is None else min_score

        retrieval_query = self._build_retrieval_query(query, history)
        effective_filters = dict(filters) if filters else {}

        # Auto-scope to an explicitly mentioned filename when no doc_ids filter is set.
        if not effective_filters.get("doc_ids"):
            mentioned_ids = self._detect_mentioned_doc_ids(retrieval_query)
            if mentioned_ids:
                doc_chunks = self.db.get_chunks_for_documents(
                    mentioned_ids,
                    limit=max(top_k, 12),
                )
                if doc_chunks:
                    for chunk in doc_chunks:
                        chunk["score"] = 1.0
                    return doc_chunks
                effective_filters["doc_ids"] = mentioned_ids

        # Search a wider candidate set when metadata filters are applied.
        search_k = max(top_k * 6, 30) if effective_filters else top_k

        query_embedding = generate_embeddings([retrieval_query])
        search_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=search_k,
        )

        if not search_results:
            return []

        score_by_id = {
            vector_id: score
            for vector_id, score in search_results
            if score >= threshold
        }

        if not score_by_id:
            return []

        ordered_ids = [
            vector_id
            for vector_id, _ in search_results
            if vector_id in score_by_id
        ]

        chunks = self.db.get_chunks_by_vector_ids(
            ordered_ids,
            filters=effective_filters or None,
        )

        enriched_chunks = []
        for chunk in chunks:
            vector_id = chunk["vector_id"]
            if vector_id not in score_by_id:
                continue
            enriched = dict(chunk)
            enriched["score"] = score_by_id[vector_id]
            enriched_chunks.append(enriched)
            if len(enriched_chunks) >= top_k:
                break

        return enriched_chunks

    def build_prompt(
        self,
        query: str,
        chunks: list[dict],
        history: list[dict] | None = None,
    ) -> str:
        """
        Builds a grounded RAG prompt from the user query, optional conversation
        history, and retrieved chunks.
        """

        context_blocks = []
        for index, chunk in enumerate(chunks, start=1):
            source_name = chunk.get("file_name", "Unknown document")
            text = chunk.get("chunk_text", "").strip()
            context_blocks.append(
                f"[Document {index}: {source_name}]\n{text}"
            )

        joined_context = "\n\n---\n\n".join(context_blocks)

        mentioned_ids = self._detect_mentioned_doc_ids(query)
        if mentioned_ids:
            doc_names = ", ".join(
                sorted({c.get("file_name", "") for c in chunks if c.get("file_name")})
            )
            return (
                "You are Highwatch AI, an enterprise knowledge assistant.\n"
                f"The user wants to see the contents of the document: {doc_names}.\n"
                "Using ONLY the Context below, accurately list and summarize all sections, "
                "headings, and key points in the document in order. Do NOT solve exercises "
                "or invent content that is not written in the Context.\n\n"
                f"Context:\n{joined_context}\n\n"
                f"Question: {query.strip()}\n\n"
                "Answer:"
            )

        history_section = ""
        if history:
            recent = history[-4:]
            history_lines = [
                f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '').strip()}"
                for m in recent
                if m.get("content")
            ]
            if history_lines:
                history_section = "Recent conversation:\n" + "\n".join(history_lines) + "\n\n"

        return (
            "You are Highwatch AI, an enterprise knowledge assistant.\n"
            "If the user's message is purely a casual greeting, small talk, or thank-you "
            "(with no question about documents), reply briefly and warmly and start your "
            "response with [NO_SOURCES].\n"
            "Otherwise, answer the user's question thoroughly using ONLY the supplied document context below.\n"
            "If the user asks a follow-up (such as 'thats it?' or 'anything else?'), check the "
            "supplied context and provide any remaining details or confirm if everything was covered.\n"
            "Do NOT use outside knowledge or make assumptions beyond what is stated.\n"
            "Only if the supplied context is completely unrelated and does not contain enough information, "
            f'respond with exactly: "{INSUFFICIENT_CONTEXT_ANSWER}"\n\n'
            f"Context:\n{joined_context}\n\n"
            f"{history_section}"
            f"Question: {query.strip()}\n\n"
            "Answer:"
        )

    def _build_no_context_prompt(
        self,
        query: str,
        history: list[dict] | None = None,
    ) -> str:
        """
        Prompt used when no document chunks matched above the similarity threshold:
        allows natural replies to casual greetings/small talk while strictly
        refusing any factual or document question.
        """

        history_section = ""
        if history:
            recent = history[-4:]
            history_lines = [
                f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '').strip()}"
                for m in recent
                if m.get("content")
            ]
            if history_lines:
                history_section = "Recent conversation:\n" + "\n".join(history_lines) + "\n\n"

        return (
            "You are Highwatch AI, an assistant over the user's Google Drive documents.\n"
            "No relevant document excerpts matched the user's message.\n"
            "If the user's message is purely a casual greeting, small talk, or thank-you "
            "(for example: hi, hiii, hello, how are you, thanks), respond briefly and warmly, "
            "and invite them to ask about their documents.\n"
            "For ANY factual, technical, or document-related question, you MUST respond with "
            f'exact text: "{INSUFFICIENT_CONTEXT_ANSWER}"\n\n'
            f"{history_section}"
            f"User message: {query.strip()}\n\n"
            "Answer:"
        )

    def _format_answer(self, answer: str, chunks: list[dict]) -> dict:
        if INSUFFICIENT_CONTEXT_ANSWER.lower() in answer.lower():
            return {
                "answer": INSUFFICIENT_CONTEXT_ANSWER,
                "sources": [],
                "chunks_used": 0,
                "grounded": False,
                "cached": False,
            }

        if answer.lstrip().startswith("[NO_SOURCES]"):
            cleaned = answer.lstrip()[len("[NO_SOURCES]"):].strip()
            if not cleaned:
                cleaned = "Hello! How can I help you with your Google Drive documents?"
            return {
                "answer": cleaned,
                "sources": [],
                "chunks_used": 0,
                "grounded": False,
                "cached": False,
            }

        sources = []
        seen_sources = set()
        for chunk in chunks:
            file_name = chunk.get("file_name")
            if file_name and file_name not in seen_sources:
                seen_sources.add(file_name)
                sources.append(file_name)

        return {
            "answer": answer,
            "sources": sources,
            "chunks_used": len(chunks),
            "grounded": True,
            "cached": False,
        }

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
        history: list[dict] | None = None,
    ) -> dict:
        """
        Synchronous RAG question answering with caching and metadata filtering.
        """

        cache_key = self._make_cache_key(query, top_k, filters, history)
        cached = self._get_cached_answer(cache_key)
        if cached is not None:
            return cached

        chunks = self.retrieve(
            query=query,
            top_k=top_k,
            filters=filters,
            history=history,
        )

        if not chunks:
            if not self.db.get_all_documents():
                return {
                    "answer": INSUFFICIENT_CONTEXT_ANSWER,
                    "sources": [],
                    "chunks_used": 0,
                    "grounded": False,
                    "cached": False,
                }
            prompt = self._build_no_context_prompt(query=query, history=history)
            answer = self.llm_client.generate(prompt)
            return {
                "answer": answer,
                "sources": [],
                "chunks_used": 0,
                "grounded": False,
                "cached": False,
            }

        prompt = self.build_prompt(query=query, chunks=chunks, history=history)
        answer = self.llm_client.generate(prompt)
        result = self._format_answer(answer, chunks)
        self._store_cached_answer(cache_key, result)
        return result

    async def aask(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict | None = None,
        history: list[dict] | None = None,
    ) -> dict:
        """
        Asynchronous RAG question answering using non-blocking Ollama generation.
        """

        cache_key = self._make_cache_key(query, top_k, filters, history)
        cached = self._get_cached_answer(cache_key)
        if cached is not None:
            return cached

        chunks = self.retrieve(
            query=query,
            top_k=top_k,
            filters=filters,
            history=history,
        )

        if not chunks:
            if not self.db.get_all_documents():
                return {
                    "answer": INSUFFICIENT_CONTEXT_ANSWER,
                    "sources": [],
                    "chunks_used": 0,
                    "grounded": False,
                    "cached": False,
                }
            prompt = self._build_no_context_prompt(query=query, history=history)
            if hasattr(self.llm_client, "agenerate"):
                answer = await self.llm_client.agenerate(prompt)
            else:
                answer = self.llm_client.generate(prompt)
            return {
                "answer": answer,
                "sources": [],
                "chunks_used": 0,
                "grounded": False,
                "cached": False,
            }

        prompt = self.build_prompt(query=query, chunks=chunks, history=history)
        if hasattr(self.llm_client, "agenerate"):
            answer = await self.llm_client.agenerate(prompt)
        else:
            answer = self.llm_client.generate(prompt)
        result = self._format_answer(answer, chunks)
        self._store_cached_answer(cache_key, result)
        return result
