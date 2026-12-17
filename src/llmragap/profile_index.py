"""Search over a snapshot of the candidate's documents, in memory.

build_index.py reads the candidate's PDFs, embeds their chunks and writes them to a JSON
snapshot (data/profile_index.json: each chunk's text, metadata and embedding). The chat
API loads that snapshot and searches it in memory, so the deployed function (Vercel)
needs neither a vector database nor a writable disk. A CV has a few dozen chunks, so a
plain matrix product is fast enough.

    index = ProfileIndex()                                       # loads the snapshot
    index.search("profile_docs", "Python experience", "hybrid", 4)  # -> Documents, best first

Search modes: semantic, keyword (BM25) or hybrid (both, merged by reciprocal rank fusion).
"""

import json
import logging
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from llmragap.app_config import DEFAULT_CHUNKS_RETRIEVED, DEFAULT_SELECTION_MODE, PROFILE_COLLECTION, SEARCH_MODES
from llmragap.bm25_search import KeywordIndex

logger = logging.getLogger(__name__)

# Inside the package, so it is deployed with the code (Vercel bundles the files it can reach).
SNAPSHOT_PATH = Path(__file__).resolve().parent / "data" / "profile_index.json"
SNAPSHOT_VERSION = 1


# ---------- embeddings with cost tracking (shared with build_index.py) ----------


class UsageTracker:
    """Adds up the tokens and cost OpenRouter bills for embedding calls (thread-safe)."""

    def __init__(self):
        """Start at zero. totals is a plain dict so callers can read it directly."""
        self.lock = threading.Lock()
        self.totals = {"tokens": 0, "cost_usd": 0.0}

    def record(self, response: httpx.Response) -> None:
        """httpx response hook: add the usage block of an /embeddings response.

        The response ends with {..., "usage": {"prompt_tokens", "cost", ...}}; only that
        small block is decoded, not the (possibly huge) vector data.
        """
        if not response.url.path.endswith("/embeddings") or response.status_code != 200:
            return
        response.read()
        text = response.text
        start = text.rfind('"usage"')
        if start == -1:
            return
        try:
            usage, _ = json.JSONDecoder().raw_decode(text, text.index("{", start))
        except ValueError:
            return
        with self.lock:
            self.totals["tokens"] += int(usage.get("prompt_tokens", 0))
            self.totals["cost_usd"] += float(usage.get("cost", 0.0))


def openrouter_embeddings(model: str, tracker: UsageTracker) -> OpenAIEmbeddings:
    """An embeddings client for an OpenRouter model whose billed usage goes to tracker."""
    return OpenAIEmbeddings(
        model=model,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        check_embedding_ctx_length=False,
        # LangChain drops the "usage" block of the response; this hook reads it first.
        http_client=httpx.Client(event_hooks={"response": [tracker.record]}),
    )


def reciprocal_rank_fusion(result_lists: list[list[Document]], k: int, rrf_k: int = 60) -> list[Document]:
    """Merge several ranked lists. A chunk ranked high in either list (or in both) wins.

    Each chunk scores 1 / (rrf_k + rank) per list it appears in; scores are summed.
    """
    scores: dict[str, float] = {}
    by_key: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = doc.id or doc.page_content
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            by_key.setdefault(key, doc)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [by_key[key] for key in ranked[:k]]


# ---------- snapshot ----------


def file_name(path: str) -> str:
    """The file name of a Windows or POSIX path ("C:\\docs\\cv.pdf" or "/docs/cv.pdf" -> "cv.pdf")."""
    return re.split(r"[\\/]", path)[-1]


def public_metadata(metadata: dict | None) -> dict:
    """A chunk's metadata for the snapshot: the source reduced to its file name."""
    metadata = dict(metadata or {})
    if "source" in metadata:
        metadata["source"] = file_name(str(metadata["source"]))
    return metadata


def write_snapshot(
    embedding_model: str,
    ids: list[str],
    texts: list[str],
    metadatas: list[dict],
    embeddings: list[list[float]],
    path: Path = SNAPSHOT_PATH,
) -> Path:
    """Write the documents' chunks with their embeddings as the snapshot the chat API reads.

    Only the file name of each chunk's source is kept, not the local path: the snapshot is
    deployed, and a Windows path wouldn't split into a file name on Linux anyway.
    """
    chunks = [
        {"id": i, "text": t or "", "metadata": public_metadata(m), "embedding": [float(x) for x in e]}
        for i, t, m, e in zip(ids, texts, metadatas, embeddings)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": SNAPSHOT_VERSION, "embedding_model": embedding_model, "chunks": chunks}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)  # readers never see a half-written file
    return path


class ProfileIndex:
    """The snapshot's chunks in memory, searchable by meaning and by keyword.

    A missing snapshot gives an empty index (every search returns nothing, so the agent
    says it couldn't find the answer) and a warning in the log.
    """

    def __init__(self, path: Path = SNAPSHOT_PATH, embeddings_factory: Callable | None = None):
        """Load the snapshot. embeddings_factory(model, tracker) replaces the OpenRouter
        client (for tests)."""
        self.path = path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            logger.warning("No document snapshot at %s: run build_index.py first.", path)
            data = {"embedding_model": None, "chunks": []}
        self.embedding_model = data.get("embedding_model")
        chunks = data.get("chunks", [])
        self.docs = [Document(page_content=c["text"], metadata=c["metadata"], id=c["id"]) for c in chunks]
        matrix = np.array([c["embedding"] for c in chunks], dtype=np.float32)
        if len(chunks):
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.where(norms == 0, 1, norms)  # unit rows: dot product = cosine
        self.matrix = matrix
        self.keyword_index = KeywordIndex([d.page_content for d in self.docs])
        self.usage = UsageTracker()
        self.total_usage = self.usage.totals  # query embedding cost
        factory = embeddings_factory or openrouter_embeddings
        self.embeddings = factory(self.embedding_model, self.usage) if self.embedding_model else None

    def __len__(self) -> int:
        """Number of chunks in the snapshot."""
        return len(self.docs)

    def semantic_search(self, query: str, k: int) -> list[Document]:
        """Embedding search; each result's cosine distance is in metadata["score"] (lower = closer)."""
        if not self.docs or self.embeddings is None:
            return []
        q = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        similarity = self.matrix @ q
        best = np.argsort(-similarity)[:k]
        return [self._copy(int(i), score=float(1.0 - similarity[i])) for i in best]

    def keyword_search(self, query: str, k: int) -> list[Document]:
        """BM25 keyword search over the chunks' text."""
        return [self._copy(i) for i, _ in self.keyword_index.search(query, top_n=k, mode="text")]

    def search(
        self,
        collection_name: str = PROFILE_COLLECTION,
        query: str = "",
        selection_mode: str = DEFAULT_SELECTION_MODE,
        chunks_retrieved: int = DEFAULT_CHUNKS_RETRIEVED,
    ) -> list[Document]:
        """Search the snapshot (the collection name is checked because the snapshot holds
        only the profile collection). Returns up to chunks_retrieved chunks, best first."""
        if selection_mode not in SEARCH_MODES:
            raise ValueError(f"selection_mode must be one of {SEARCH_MODES}, got {selection_mode!r}")
        if collection_name != PROFILE_COLLECTION:
            raise ValueError(f"The snapshot only holds '{PROFILE_COLLECTION}', not '{collection_name}'.")
        if selection_mode == "semantic":
            return self.semantic_search(query, chunks_retrieved)
        if selection_mode == "keyword":
            return self.keyword_search(query, chunks_retrieved)
        candidates = chunks_retrieved * 3  # hybrid: extra candidates from each method, then fuse
        return reciprocal_rank_fusion(
            [self.semantic_search(query, candidates), self.keyword_search(query, candidates)], chunks_retrieved
        )

    def _copy(self, i: int, score: float | None = None) -> Document:
        """A fresh Document for result i, so a score never changes the shared chunk."""
        doc = self.docs[i]
        metadata = dict(doc.metadata)
        if score is not None:
            metadata["score"] = score
        return Document(page_content=doc.page_content, metadata=metadata, id=doc.id)
