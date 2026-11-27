"""Local knowledge base (generic reference notes only).

Folder: %APPDATA%\\Herbert\\kb  (docs in kb\\docs, index in kb\\index). The path is
injectable for tests. Herbert persists ONLY this generic corpus and its index;
it never stores the CV, the advert, chats or keys, and the KB is never read
for the CV.

Every failure is reported as a contract code in `last_error` (kb_failed,
kb_too_large, embed_model_unavailable, ...); searching never raises.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import unicodedata
from pathlib import Path
from typing import Any, Callable

from .. import ingestion
from . import store
from .chunker import Chunk, chunk_text
from .embeddings import (
    EMBED_MODEL,
    EmbeddingUnavailable,
    embed_query,
    embed_texts,
    text_hash,
)
from .retriever import Retriever, cap_snippets

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".md", ".txt", ".pdf", ".docx"})
MAX_DOCS = 200
MAX_DOC_CHARS = 500_000  # decoded text of ONE document (SEC-07)
MAX_TOTAL_CHUNKS = 20_000  # whole index (SEC-07)
MAX_FILE_BYTES = ingestion.MAX_FILE_SIZE_BYTES  # 10 MB, same as CV ingestion
MAX_QUERY_CHARS = 2000
EMBED_SLICE = 64
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
             *(f"lpt{i}" for i in range(1, 10))}


class KbError(Exception):
    """KB failure carrying a contract error code."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


def default_root() -> Path:
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) if appdata else Path(os.path.expanduser("~")) / "AppData" / "Roaming"
    return base / "Herbert" / "kb"


_EXT_RE = re.compile(r"\.[a-z0-9]{1,8}")


def sanitise_name(name: str, ext: str | None = None) -> str:
    """File name safe to create inside kb\\docs (no path parts, no odd chars).

    `ext` is the ALREADY VALIDATED lowercase suffix (".md", ".txt" ...). It is
    stripped from the base name, the stem is sanitised on its own ([^\\w\\- ] ->
    "_", trimmed, max 80 chars, reserved device names prefixed) and the returned
    extension only ever contains [a-z0-9.] (so no ":" alternate data streams).
    Without `ext` the suffix is taken from the name only if it is a supported
    one, otherwise there is none (the whole name becomes the stem)."""
    base = os.path.basename(str(name).replace("\\", "/"))
    base = unicodedata.normalize("NFKC", base)
    if ext is None:
        cand = os.path.splitext(base)[1].lower()
        ext = cand if cand in SUPPORTED_EXTENSIONS else ""
    ext = ext.lower()
    if not _EXT_RE.fullmatch(ext):
        ext = ""
    stem = base[: len(base) - len(ext)] if ext and base.lower().endswith(ext) else base
    stem = re.sub(r"[^\w\- ]", "_", stem, flags=re.UNICODE).strip(" ._") or "doc"
    stem = stem[:80].rstrip(" ._") or "doc"
    if stem.lower() in _RESERVED:
        stem = "_" + stem
    return stem + ext


class KnowledgeBase:
    def __init__(
        self,
        root: Path | str | None = None,
        emit: Callable[[dict[str, Any]], None] | None = None,
        spawn: Callable[[Callable[[], None]], None] | None = None,
    ) -> None:
        self.root = Path(root) if root is not None else default_root()
        self._emit_cb = emit
        self._spawn = spawn or self._spawn_thread
        self._lock = threading.RLock()  # state
        self._index_lock = threading.Lock()  # one indexing run at a time
        self._gen = 0  # bumped by clear(): stale indexing runs discard their result
        self._indexing = False
        self._dirty = False  # a reindex was requested while a run was in flight
        self._embed_ok = True
        self._last_error: str | None = None
        self._n_chunks = 0
        self._retriever: Retriever | None = None
        self._loaded = False

    # ------------------------------------------------------------ paths / state
    @property
    def docs_dir(self) -> Path:
        return self.root / "docs"

    @property
    def index_dir(self) -> Path:
        return self.root / "index"

    @staticmethod
    def _spawn_thread(fn: Callable[[], None]) -> None:
        threading.Thread(target=fn, daemon=True, name="herbert-kb-index").start()

    def _doc_files(self) -> list[Path]:
        try:
            return sorted(
                (p for p in self.docs_dir.iterdir()
                 if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
                key=lambda p: p.name.lower(),
            )
        except OSError:
            return []

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            idx = store.load(self.index_dir)
            self._retriever = None
            if idx is not None:
                vectors = idx.vectors_for_chunks(text_hash)
                self._retriever = Retriever(idx.chunks, vectors)
                self._n_chunks = len(idx.chunks)
                self._embed_ok = vectors is not None or not idx.chunks
            else:
                self._n_chunks = 0
            self._loaded = True

    def status(self) -> dict[str, Any]:
        self._ensure_loaded()
        with self._lock:
            return {
                "path": str(self.root),
                "docs": len(self._doc_files()),
                "chunks": self._n_chunks,
                "indexing": self._indexing,
                "embed_model": EMBED_MODEL,
                "embed_available": self._embed_ok,
                "last_error": self._last_error,
            }

    def _emit(self) -> None:
        if self._emit_cb is not None:
            try:
                self._emit_cb(self.status())
            except Exception as exc:  # events must never break indexing
                log.warning("kb event failed: %s", type(exc).__name__)

    def _set_error(self, code: str | None) -> None:
        with self._lock:
            self._last_error = code

    # ------------------------------------------------------------ documents
    def add_files(self, paths: list[str]) -> list[str]:
        """Validate, then copy the files into kb\\docs under sanitised,
        never-overwriting names. Raises KbError before copying anything if a
        file is not acceptable. Returns the stored names."""
        existing = len(self._doc_files())
        checked: list[Path] = []
        for raw in paths:
            p = Path(str(raw))
            if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise KbError("kb_unsupported_file", "only .md .txt .pdf .docx")
            try:
                if not p.is_file():
                    raise KbError("kb_failed", "not a file")
                if p.stat().st_size > MAX_FILE_BYTES:
                    raise KbError("kb_too_large", "limit 10 MB")
            except OSError as exc:
                raise KbError("kb_failed", type(exc).__name__) from None
            checked.append(p)
        if existing + len(checked) > MAX_DOCS:
            raise KbError("kb_failed", f"limit {MAX_DOCS} documents")
        try:
            self.docs_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise KbError("kb_failed", type(exc).__name__) from None
        stored: list[str] = []
        for p in checked:
            try:
                with open(p, "rb") as fh:
                    data = fh.read(MAX_FILE_BYTES + 1)
                if len(data) > MAX_FILE_BYTES:
                    raise KbError("kb_too_large", "limit 10 MB")
                stored.append(self._write_unique(sanitise_name(p.name, p.suffix.lower()), data))
            except OSError as exc:
                raise KbError("kb_failed", type(exc).__name__) from None
        return stored

    def _write_unique(self, name: str, data: bytes) -> str:
        stem, ext = os.path.splitext(name)
        for n in range(0, 10_000):
            candidate = name if n == 0 else f"{stem}_{n}{ext}"
            try:
                with open(self.docs_dir / candidate, "xb") as fh:  # never overwrite
                    fh.write(data)
                return candidate
            except FileExistsError:
                continue
        raise KbError("kb_failed", "no free file name")

    def _read_doc(self, path: Path) -> str:
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                raise KbError("kb_too_large", path.name)
            with open(path, "rb") as fh:
                data = fh.read(MAX_FILE_BYTES + 1)
        except OSError as exc:
            raise KbError("kb_failed", type(exc).__name__) from None
        if path.suffix.lower() in (".pdf", ".docx"):
            try:
                return ingestion.extract_text(path.name, data)
            except ingestion.FileTooLarge:
                raise KbError("kb_too_large", path.name) from None
            except ingestion.IngestionError:
                raise KbError("kb_failed", path.name) from None
        text = data.decode("utf-8", errors="replace")
        if len(text) > MAX_DOC_CHARS:
            raise KbError("kb_too_large", path.name)
        return text

    # ------------------------------------------------------------ indexing
    def reindex_async(self) -> bool:
        """Start indexing in a background thread. False if already running."""
        with self._lock:
            if self._indexing:
                self._dirty = True  # the running indexer loops once more (QA-04)
                return False
            self._indexing = True
            self._last_error = None
        self._emit()
        self._spawn(self._run_index)
        return True

    def _run_index(self) -> None:
        with self._index_lock:  # serialises runs; indexing flag set by the caller
            while True:
                with self._lock:
                    self._dirty = False
                    self._indexing = True
                try:
                    self._index_body()
                except Exception as exc:
                    log.error("kb indexing failed: %s", type(exc).__name__)
                    self._set_error("kb_failed")
                with self._lock:
                    again = self._dirty
                    if not again:
                        self._indexing = False
                self._emit()
                if not again:
                    return

    def index_now(self) -> None:
        """Synchronous indexing (what the thread runs); used by tests."""
        with self._lock:
            self._indexing = True
            self._last_error = None
        self._run_index()

    def _index_body(self) -> None:
        with self._lock:
            gen = self._gen
        old = store.load(self.index_dir)
        cache = dict(old.cache) if old is not None and old.embed_model == EMBED_MODEL else {}
        chunks: list[Chunk] = []
        err: str | None = None
        files = self._doc_files()
        for path in files:
            if self._gen != gen:
                return
            try:
                chunks.extend(chunk_text(self._read_doc(path), path.name))
            except KbError as exc:
                err = err or exc.code
            if len(chunks) > MAX_TOTAL_CHUNKS:
                del chunks[MAX_TOTAL_CHUNKS:]
                err = "kb_too_large"  # SEC-07: stop indexing further documents
                break
            with self._lock:
                self._n_chunks = len(chunks)
            self._emit()
        if len({v.shape for v in cache.values()}) > 1:
            cache = {}  # mixed vector sizes: start from scratch (needs re-embedding)
        hashes = [text_hash(c.embed_text) for c in chunks]
        texts_by_hash = dict(zip(hashes, (c.embed_text for c in chunks)))
        need = [h for h in texts_by_hash if h not in cache]  # only NEW chunks
        embed_ok = True
        try:
            for i in range(0, len(need), EMBED_SLICE):
                if self._gen != gen:
                    return
                part = need[i:i + EMBED_SLICE]
                vecs = embed_texts([texts_by_hash[h] for h in part])
                cache.update(zip(part, vecs))
                self._emit()
        except EmbeddingUnavailable:
            embed_ok = False
            err = err or "embed_model_unavailable"
        with self._lock:
            if self._gen != gen:
                return
            current = {h: cache[h] for h in texts_by_hash if h in cache}
            if len({v.shape for v in current.values()}) > 1:
                # Old and new vectors differ in size: keep only the newest size;
                # the rest is missing and gets embedded by the next reindex.
                fresh = {cache[h].shape for h in need if h in cache}
                keep = fresh.pop() if len(fresh) == 1 else next(iter({v.shape for v in current.values()}))
                current = {h: v for h, v in current.items() if v.shape == keep}
                embed_ok = False
                err = err or "embed_model_unavailable"
            index = store.Index(chunks, EMBED_MODEL, current, len(files))
            if files:
                store.save(self.index_dir, index)
            else:
                shutil.rmtree(self.index_dir, ignore_errors=True)
            vectors = index.vectors_for_chunks(text_hash)
            self._retriever = Retriever(chunks, vectors) if chunks else None
            self._n_chunks = len(chunks)
            self._embed_ok = embed_ok and (vectors is not None or not chunks)
            self._last_error = err
            self._loaded = True

    def clear(self) -> None:
        """Delete every document and the index under the KB folder."""
        with self._lock:
            self._gen += 1
            self._dirty = False
            self._retriever = None
            self._n_chunks = 0
            self._last_error = None
            self._embed_ok = True
            self._loaded = True
            try:
                if self._is_link(self.root):  # never follow a link out of the KB folder
                    self._unlink(self.root)
                    return
                if not self.root.is_dir():
                    return
                children = list(self.root.iterdir())
            except OSError as exc:
                self._last_error = "kb_failed"
                raise KbError("kb_failed", type(exc).__name__) from None
            for child in children:
                try:
                    if self._is_link(child):  # SEC-09: symlink / NTFS junction: remove the link only
                        self._unlink(child)
                    elif child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
                except OSError as exc:
                    self._last_error = "kb_failed"
                    raise KbError("kb_failed", type(exc).__name__) from None

    @staticmethod
    def _is_link(path: Path) -> bool:
        return path.is_symlink() or path.is_junction()

    @staticmethod
    def _unlink(path: Path) -> None:
        """Remove a symlink / junction itself, never its target."""
        try:
            path.unlink()
        except (OSError, PermissionError):
            os.rmdir(path)  # directory links on Windows

    # ------------------------------------------------------------ search
    def search(self, query: str, k: int) -> list[tuple[str, str]]:
        """[(title, text)] capped at ~3000 chars; [] on a miss or any failure.
        The query embedding is computed locally (Ollama on 127.0.0.1)."""
        try:
            self._ensure_loaded()
            with self._lock:
                retriever = self._retriever
            if retriever is None or not retriever.chunks:
                return []
            query = query[:MAX_QUERY_CHARS]
            qv = None
            if retriever.has_vectors:
                try:
                    qv = embed_query(query)
                except EmbeddingUnavailable:
                    with self._lock:
                        self._embed_ok = False
                        self._last_error = "embed_model_unavailable"
            return cap_snippets(retriever.search(query, k, qv))
        except Exception as exc:
            log.warning("kb search failed: %s", type(exc).__name__)
            self._set_error("kb_failed")
            return []
