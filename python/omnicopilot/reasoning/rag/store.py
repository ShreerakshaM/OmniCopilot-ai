"""Knowledge store for retrieval-augmented reasoning.

An in-memory vector store with pluggable embeddings. The default ``HashingEmbedder`` is
deterministic and dependency-free (feature hashing of unigrams and bigrams), so the whole
retrieval path is testable offline and reproducible. For better semantic recall use
``SentenceTransformerEmbedder`` (e.g. a BGE model) when ``sentence-transformers`` is
installed. A Qdrant backend is NOT implemented: at this project's corpus size (a few
hundred chunks) an in-memory index is simpler and just as fast; swap the store if the corpus
grows.

Retrieval = cosine similarity over chunk embeddings, then a light lexical rerank (share of
query terms present in the chunk) because hashing embeddings are coarse.
"""

from __future__ import annotations

import json
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

_WORD = re.compile(r"[a-z0-9][a-z0-9\-_.]*[a-z0-9]|[a-z0-9]")
_STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the "
                  "this to was were will with".split())


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens without stop words."""
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> npt.NDArray[np.float32]: ...


class HashingEmbedder:
    """Deterministic bag-of-ngrams embedding via the hashing trick (unit-length rows)."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            msg = "dim must be positive"
            raise ValueError(msg)
        self.dim = dim

    def embed(self, texts: list[str]) -> npt.NDArray[np.float32]:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, text in enumerate(texts):
            toks = tokenize(text)
            grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for g in grams:
                h = zlib.crc32(g.encode())
                out[r, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
            out[r] = np.sign(out[r]) * np.sqrt(np.abs(out[r]))  # Sublinear term weighting.
            n = float(np.linalg.norm(out[r]))
            if n > 0.0:
                out[r] /= n
        return out


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model (e.g. ``BAAI/bge-large-en-v1.5``). Optional."""

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> npt.NDArray[np.float32]:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True),
                          dtype=np.float32)


@dataclass
class RetrievedDocument:
    """A chunk retrieved from the knowledge base."""

    content: str
    source: str
    score: float
    metadata: dict[str, str] = field(default_factory=dict)


def chunk_text(text: str, chunk_words: int = 120, overlap_words: int = 20) -> list[str]:
    """Split into overlapping word windows (empty text -> no chunks)."""
    if chunk_words <= 0 or not 0 <= overlap_words < chunk_words:
        msg = "need chunk_words > 0 and 0 <= overlap_words < chunk_words"
        raise ValueError(msg)
    words = text.split()
    if not words:
        return []
    step = chunk_words - overlap_words
    return [" ".join(words[i : i + chunk_words])
            for i in range(0, max(len(words) - overlap_words, 1), step)]


class KnowledgeStore:
    """In-memory vector store with chunking, cosine retrieval and lexical rerank."""

    SUFFIXES = (".md", ".txt", ".rst")

    def __init__(self, embedder: Embedder | None = None, chunk_words: int = 120,
                 overlap_words: int = 20, rerank_weight: float = 0.25) -> None:
        if not 0.0 <= rerank_weight <= 1.0:
            msg = "rerank_weight must be in [0, 1]"
            raise ValueError(msg)
        self._embedder = embedder or HashingEmbedder()
        self._chunk_words, self._overlap = chunk_words, overlap_words
        self._rerank = rerank_weight
        self._texts: list[str] = []
        self._sources: list[str] = []
        self._meta: list[dict[str, str]] = []
        self._emb = np.zeros((0, self._embedder.dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._texts)

    def add_text(self, text: str, source: str, metadata: dict[str, str] | None = None) -> int:
        """Chunk, embed and add `text`; returns the number of chunks added."""
        chunks = chunk_text(text, self._chunk_words, self._overlap)
        if not chunks:
            return 0
        emb = self._embedder.embed(chunks)
        self._emb = np.vstack([self._emb, emb]) if len(self._emb) else emb
        self._texts += chunks
        self._sources += [source] * len(chunks)
        self._meta += [dict(metadata or {}) for _ in chunks]
        return len(chunks)

    def index_documents(self, documents_dir: Path) -> int:
        """Index every .md/.txt/.rst file under a directory (recursive).

        Returns:
            Number of CHUNKS added (a document yields several).
        """
        root = Path(documents_dir)
        if not root.is_dir():
            msg = f"{root} is not a directory"
            raise NotADirectoryError(msg)
        total = 0
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in self.SUFFIXES:
                total += self.add_text(path.read_text(errors="replace"),
                                       str(path.relative_to(root)), {"path": str(path)})
        return total

    def search(self, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        """Top-K chunks for `query` (cosine, then lexical rerank). Empty store -> []."""
        if top_k <= 0:
            msg = "top_k must be positive"
            raise ValueError(msg)
        if not self._texts or not query.strip():
            return []
        q = self._embedder.embed([query])[0]
        cos = self._emb @ q
        q_terms = set(tokenize(query))
        overlap = np.array([
            len(q_terms & set(tokenize(t))) / len(q_terms) if q_terms else 0.0
            for t in self._texts])
        score = (1.0 - self._rerank) * cos + self._rerank * overlap
        order = np.argsort(-score, kind="stable")[:top_k]
        return [RetrievedDocument(self._texts[i], self._sources[i], float(score[i]),
                                  dict(self._meta[i])) for i in order]

    def save(self, directory: Path) -> None:
        """Persist chunks and embeddings."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.json").write_text(json.dumps(
            {"texts": self._texts, "sources": self._sources, "meta": self._meta}))
        np.save(d / "embeddings.npy", self._emb)

    def load(self, directory: Path) -> None:
        """Replace the contents with a saved store (must use a compatible embedder)."""
        d = Path(directory)
        data = json.loads((d / "chunks.json").read_text())
        emb = np.load(d / "embeddings.npy")
        if emb.shape[0] != len(data["texts"]) or (len(emb) and emb.shape[1] != self._embedder.dim):
            msg = "saved store does not match this embedder or is corrupt"
            raise ValueError(msg)
        self._texts, self._sources, self._meta, self._emb = (
            data["texts"], data["sources"], data["meta"], emb.astype(np.float32))
