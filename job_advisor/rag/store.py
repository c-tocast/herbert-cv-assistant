"""On-disk index: ONE numpy .npz (no pickle) with JSON metadata.

Arrays: meta (JSON string: chunks + embedding info), hashes (sha256 of each
cached embedded text), vectors (float32, L2-normalised, one row per hash).
The hash->vector cache lets a reindex embed only new chunks.
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunker import Chunk

INDEX_FILE = "index.npz"
FORMAT_VERSION = 1


@dataclass
class Index:
    chunks: list[Chunk] = field(default_factory=list)
    embed_model: str = ""
    # hash of chunk.embed_text -> normalised vector (only current chunks)
    cache: dict[str, np.ndarray] = field(default_factory=dict)
    docs: int = 0

    def vectors_for_chunks(self, hash_fn) -> np.ndarray | None:
        """(n_chunks, dim) matrix, or None unless EVERY chunk has a vector."""
        if not self.chunks:
            return None
        rows = []
        for c in self.chunks:
            v = self.cache.get(hash_fn(c.embed_text))
            if v is None:
                return None
            rows.append(v)
        try:
            return np.vstack(rows).astype(np.float32)
        except ValueError:  # vectors of different sizes: the index needs a reindex
            return None


def save(index_dir: Path, index: Index) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": FORMAT_VERSION,
        "embed_model": index.embed_model,
        "docs": index.docs,
        "chunks": [{"source": c.source, "title": c.title, "text": c.text} for c in index.chunks],
    }
    hashes = list(index.cache.keys())
    dim = len(next(iter(index.cache.values()))) if index.cache else 0
    vectors = (np.vstack([index.cache[h] for h in hashes]).astype(np.float32)
               if hashes else np.zeros((0, dim), dtype=np.float32))
    tmp = index_dir / (INDEX_FILE + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, meta=np.array(json.dumps(meta, ensure_ascii=False)),
                 hashes=np.array(hashes, dtype="U64"), vectors=vectors)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, index_dir / INDEX_FILE)


def load(index_dir: Path) -> Index | None:
    """None if there is no (valid) index. Never unpickles."""
    path = index_dir / INDEX_FILE
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            hashes = [str(h) for h in z["hashes"]]
            vectors = np.asarray(z["vectors"], dtype=np.float32)
        if not isinstance(meta, dict) or not isinstance(meta.get("chunks"), list):
            return None
        if (meta.get("version") != FORMAT_VERSION or vectors.ndim != 2
                or vectors.shape[0] != len(hashes)):
            return None
        chunks = [Chunk(str(c["source"]), str(c["title"]), str(c["text"])) for c in meta["chunks"]]
        return Index(chunks, str(meta.get("embed_model", "")), dict(zip(hashes, vectors)),
                     int(meta.get("docs", 0)))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError,
            EOFError, zipfile.BadZipFile):
        return None
