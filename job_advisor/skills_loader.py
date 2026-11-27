"""Herbert-only skills: short rule files bundled in job_advisor/skills_runtime/.

ISOLATION: this module reads ONLY that package folder (resolved from __file__,
or from the PyInstaller bundle). It never touches the user's home directory or
any external skills folder. The loaded text is cached in memory and is a
constant (no volatile data), so it is safe inside the cached system prompt.
"""

from __future__ import annotations

import re
import sys
import threading
from pathlib import Path

SKILLS_DIRNAME = "skills_runtime"
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_lock = threading.Lock()
_cache: str | None = None


def skills_dir() -> Path:
    """The bundled folder (PyInstaller: <_MEIPASS>/job_advisor/skills_runtime)."""
    frozen_base = getattr(sys, "_MEIPASS", None)
    if frozen_base:
        return Path(frozen_base) / "job_advisor" / SKILLS_DIRNAME
    return Path(__file__).resolve().parent / SKILLS_DIRNAME


def strip_frontmatter(text: str) -> str:
    return _FRONTMATTER_RE.sub("", text.lstrip("﻿"), count=1).strip()


def load_skills(refresh: bool = False) -> str:
    """Deterministic string: the .md files sorted by filename, frontmatter
    removed, joined by a blank line. "" if the folder is missing."""
    global _cache
    with _lock:
        if _cache is not None and not refresh:
            return _cache
        base = skills_dir()
        parts: list[str] = []
        if base.is_dir():
            real_base = base.resolve()
            for path in sorted(base.glob("*.md"), key=lambda p: p.name):
                # SEC-13: a symlink / junction pointing outside the folder is skipped.
                if path.is_file() and path.resolve().parent == real_base:
                    body = strip_frontmatter(path.read_text(encoding="utf-8"))
                    if body:
                        parts.append(body)
        _cache = "\n\n".join(parts)
        return _cache
