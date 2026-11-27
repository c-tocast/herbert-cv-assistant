"""Local embeddings: Ollama `bge-m3` through the OpenAI-compatible
/v1/embeddings endpoint (127.0.0.1, shared OLLAMA_HTTP_CLIENT with
trust_env=False). Nothing here ever reaches a cloud provider."""

from __future__ import annotations

import hashlib
import logging

import numpy as np
import openai

from .. import anonymisation

log = logging.getLogger(__name__)

EMBED_MODEL = "bge-m3"
BATCH_SIZE = 16
REQUEST_TIMEOUT_S = 60.0
QUERY_TIMEOUT_S = 15.0


class EmbeddingUnavailable(Exception):
    """The embedding model / Ollama cannot be used (code embed_model_unavailable)."""

    code = "embed_model_unavailable"

    def __init__(self, detail: str = "") -> None:
        super().__init__(self.code)
        self.detail = detail


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_client(timeout: float = REQUEST_TIMEOUT_S):
    """Ollama client (loopback, no proxies, no retries). Patched in tests."""
    return anonymisation._local_client(timeout)


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def embed_texts(texts: list[str], client=None, timeout: float = REQUEST_TIMEOUT_S) -> np.ndarray:
    """Embed texts in batches -> float32 (n, dim) matrix of L2-normalised rows.
    Raises EmbeddingUnavailable on any failure."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    client = client or make_client(timeout)
    rows: list[list[float]] = []
    try:
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
            data = sorted(resp.data, key=lambda d: d.index)
            if len(data) != len(batch):
                raise EmbeddingUnavailable("bad embedding count")
            rows.extend(list(d.embedding) for d in data)
        matrix = np.asarray(rows, dtype=np.float32)
    except EmbeddingUnavailable:
        raise
    except (openai.OpenAIError, ValueError, TypeError, AttributeError) as exc:
        raise EmbeddingUnavailable(type(exc).__name__) from None
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise EmbeddingUnavailable("bad embeddings")
    return _normalise(matrix)


def embed_query(text: str, client=None) -> np.ndarray:
    """Normalised 1-D query vector (computed locally)."""
    return embed_texts([text], client, QUERY_TIMEOUT_S)[0]
