"""CV ingestion: pypdf / python-docx text extraction.

Limits (all violations -> file_too_large):
- 10 MB per file (os.path.getsize BEFORE reading)
- DOCX: <= 2000 zip entries and <= 50 MB uncompressed (zip-bomb guard)
- PDF: <= 30 pages
- extracted text <= MAX_CV_CHARS
Extracted text is NFKC-normalised. <200 extracted chars -> scanned-PDF warning.

N-05: the actual parsing (pypdf / python-docx, which process untrusted bytes)
runs in a ProcessPoolExecutor(max_workers=1) with a 30 s timeout; on timeout
the worker process is killed and extraction_failed is raised. The worker
(_extract_worker) is a top-level function so it is importable by the spawned
process (also when frozen by PyInstaller, see multiprocessing.freeze_support()
in app_desktop).
"""

from __future__ import annotations

import concurrent.futures
import io
import os
import zipfile

from .anonymisation import normalise_text

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MIN_EXTRACT_CHARS = 200
MAX_CV_CHARS = 40_000
MAX_DOCX_ENTRIES = 2000
MAX_DOCX_UNCOMPRESSED = 50 * 1024 * 1024
MAX_PDF_PAGES = 30
EXTRACT_TIMEOUT_S = 30.0


class IngestionError(Exception):
    code = "extraction_failed"

    def __init__(self, detail: str = "") -> None:
        super().__init__(self.code)
        self.detail = detail


class FileTooLarge(IngestionError):
    code = "file_too_large"


class UnsupportedFile(IngestionError):
    code = "unsupported_file"


class ExtractionFailed(IngestionError):
    code = "extraction_failed"


def _check_zip(data: bytes) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = z.infolist()
        if len(infos) > MAX_DOCX_ENTRIES:
            raise FileTooLarge("too many zip entries")
        if sum(i.file_size for i in infos) > MAX_DOCX_UNCOMPRESSED:
            raise FileTooLarge("uncompressed size too large")


def _extract_text_inprocess(filename: str, data: bytes) -> str:
    """Extract text from PDF/DOCX bytes (runs inside the worker process)."""
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise FileTooLarge("limit 10 MB")
    lower = filename.lower()
    if not (lower.endswith(".pdf") or lower.endswith(".docx")):
        raise UnsupportedFile("only .pdf and .docx")
    try:
        if lower.endswith(".pdf"):
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            if len(reader.pages) > MAX_PDF_PAGES:
                raise FileTooLarge("too many pages")
            parts: list[str] = []
            total = 0
            for page in reader.pages:
                t = page.extract_text() or ""
                total += len(t)
                if total > MAX_CV_CHARS:
                    raise FileTooLarge("text too long")
                parts.append(t)
            text = "\n".join(parts)
        else:
            _check_zip(data)
            from docx import Document

            doc = Document(io.BytesIO(data))
            parts = []
            total = 0
            for p in doc.paragraphs:
                total += len(p.text) + 1
                if total > MAX_CV_CHARS:
                    raise FileTooLarge("text too long")
                parts.append(p.text)
            text = "\n".join(parts)
    except IngestionError:
        raise
    except Exception as exc:
        # Only the exception type: messages may echo file content.
        raise ExtractionFailed(type(exc).__name__) from None
    text = normalise_text(text)
    if len(text) > MAX_CV_CHARS:
        raise FileTooLarge("text too long")
    return text


def _extract_worker(filename: str, data: bytes) -> tuple:
    """Top-level (picklable/importable) worker. Never raises: returns
    ("ok", text) or ("err", code, detail) so no exception has to be pickled."""
    try:
        return ("ok", _extract_text_inprocess(filename, data))
    except IngestionError as exc:
        return ("err", exc.code, exc.detail)
    except Exception as exc:  # defensive: type name only
        return ("err", "extraction_failed", type(exc).__name__)


def _test_sleep_worker(filename: str, data: bytes) -> tuple:
    """Test-only slow worker (top-level so the spawned child can import it)."""
    import time

    time.sleep(60)
    return ("ok", "")


_WORKER = _extract_worker  # indirection so tests can substitute a slow worker
_ERRORS = {"file_too_large": FileTooLarge, "unsupported_file": UnsupportedFile}


def _kill_workers(executor: concurrent.futures.ProcessPoolExecutor) -> None:
    for proc in list((getattr(executor, "_processes", None) or {}).values()):
        try:
            proc.terminate()
        except Exception:  # already gone
            pass


def extract_text(filename: str, data: bytes) -> str:
    """Extract text from PDF/DOCX bytes in a separate process with a timeout."""
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise FileTooLarge("limit 10 MB")
    lower = filename.lower()
    if not (lower.endswith(".pdf") or lower.endswith(".docx")):
        raise UnsupportedFile("only .pdf and .docx")
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=1)
    try:
        result = executor.submit(_WORKER, filename, data).result(timeout=EXTRACT_TIMEOUT_S)
    except concurrent.futures.TimeoutError:
        _kill_workers(executor)
        raise ExtractionFailed("timeout") from None
    except Exception as exc:  # BrokenProcessPool, pickling errors, ...
        _kill_workers(executor)
        raise ExtractionFailed(type(exc).__name__) from None
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    if not isinstance(result, tuple) or not result:
        raise ExtractionFailed("bad worker result")
    if result[0] == "ok" and isinstance(result[1], str):
        return result[1]
    if result[0] == "err" and len(result) == 3:
        raise _ERRORS.get(result[1], ExtractionFailed)(str(result[2]))
    raise ExtractionFailed("bad worker result")


def read_cv_file(path: str) -> tuple[str, str]:
    """Read a CV from disk with a size limit. Returns (filename, text)."""
    name = os.path.basename(path)
    lower = name.lower()
    if not (lower.endswith(".pdf") or lower.endswith(".docx")):
        raise UnsupportedFile("only .pdf and .docx")
    try:
        if os.path.getsize(path) > MAX_FILE_SIZE_BYTES:
            raise FileTooLarge("limit 10 MB")
        with open(path, "rb") as fh:
            data = fh.read(MAX_FILE_SIZE_BYTES + 1)
    except IngestionError:
        raise
    except OSError as exc:
        raise ExtractionFailed(type(exc).__name__) from None
    return name, extract_text(name, data)


def needs_scanned_pdf_warning(text: str) -> bool:
    return len(text.strip()) < MIN_EXTRACT_CHARS
