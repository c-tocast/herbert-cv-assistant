"""Volatile session state for Herbert.

All state is in memory only; closing a session or the application discards it.
Message history is kept in clear text locally; anonymisation happens only at
the single outbound point (providers.outbound_messages).
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .usage import UsageTracker


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass
class Message:
    role: str  # "user" | "assistant" | "system_note"
    content: str
    unmatched: list[str] = field(default_factory=list)
    id: str = field(default_factory=_new_id)
    created: float = field(default_factory=time.time)
    # N-01: the model's RAW (placeholder) output and the key epoch it belongs
    # to. Cloud calls re-send raw (never the restored text) while the epoch
    # still matches session.key_epoch. Never serialised to the UI.
    raw: str | None = None
    raw_epoch: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "content": self.content,
            "unmatched": list(self.unmatched),
            "created": self.created,
        }


@dataclass
class ValidationItem:
    id: str
    kind: str  # "claim" | "placeholder"
    text: str
    source: str  # "programmatic" | "llm" | "restore"
    acknowledged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "source": self.source,
            "acknowledged": self.acknowledged,
        }


@dataclass
class Validation:
    draft_id: str
    status: str  # "ok" | "unbacked" | "failed"
    items: list[ValidationItem] = field(default_factory=list)
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_id": self.draft_id,
            "status": self.status,
            "items": [i.to_dict() for i in self.items],
            "detail": self.detail,
        }


@dataclass
class Session:
    """In-memory state of one chat session."""

    id: str = field(default_factory=_new_id)
    title: str = ""
    cv_name: str | None = None
    cv_text: str = ""
    advert_text: str = ""
    messages: list[Message] = field(default_factory=list)
    provider: str = "local"
    model: str = ""
    # Local Ollama model used to detect names for anonymisation ("" = auto).
    anonymisation_model: str = ""
    # Cached anonymisation key: placeholder -> real value. Computed once per
    # session (first cloud use after loading the CV) and then reused.
    redaction_key: dict[str, str] | None = None
    redaction_model: str = ""
    key_epoch: int = 0
    validation: Validation | None = None
    gen_token: int = 0
    # Token / cost accounting and budget (thread-safe, memory only).
    usage: UsageTracker = field(default_factory=UsageTracker, repr=False)
    # Nonce of the CV/advert context block: stable for the session so the
    # prompt cache can hit; regenerated when the CV or advert changes.
    ctx_nonce: str = ""
    ctx_nonce_sig: int | None = None
    generating: bool = False
    validating: bool = False
    exporting: bool = False
    # lock: short critical sections over state. key_lock: serialises the
    # (possibly slow) key computation and key mutation.
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    key_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # ---- helpers ----
    def last_draft(self) -> Message | None:
        with self.lock:
            for m in reversed(self.messages):
                if m.role == "assistant":
                    return m
        return None

    def invalidate_key(self) -> None:
        """Drop the cached anonymisation key (CV or anonymisation model changed)."""
        with self.lock:
            self.redaction_key = None
            self.redaction_model = ""
            self.key_epoch += 1

    def context_nonce(self, cv_text: str, advert_text: str) -> str:
        """Per-session nonce for the nonce-fenced CV/advert block. Generated
        once and regenerated only when the CV or the advert text changes."""
        from .prompts import new_nonce

        sig = hash((cv_text, advert_text))
        with self.lock:
            if not self.ctx_nonce or self.ctx_nonce_sig != sig:
                self.ctx_nonce = new_nonce()
                self.ctx_nonce_sig = sig
            return self.ctx_nonce

    def bump_token(self) -> int:
        with self.lock:
            self.gen_token += 1
            return self.gen_token

    def can_export(self) -> bool:
        with self.lock:
            draft = self.last_draft()
            v = self.validation
            if draft is None or v is None:
                return False
            if v.draft_id != draft.id or v.status == "failed":
                return False
            return all(i.acknowledged for i in v.items)

    def to_info(self) -> dict[str, Any]:
        with self.lock:
            return {
                "id": self.id,
                "title": self.title,
                "provider": self.provider,
                "model": self.model,
                "cv_name": self.cv_name,
                "has_advert": bool(self.advert_text.strip()),
                "generating": self.generating,
                "validating": self.validating,
                "exporting": self.exporting,
                "can_export": self.can_export(),
                "validation": self.validation.to_dict() if self.validation else None,
                "usage": self.usage.to_dict(),
            }


class SessionManager:
    """Thread-safe registry of sessions (id -> Session)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, Session] = {}

    def create(self, provider: str = "local") -> Session:
        s = Session(provider=provider)
        with self._lock:
            self._sessions[s.id] = s
        return s

    def get(self, session_id: str) -> Session | None:
        if not isinstance(session_id, str):
            return None
        with self._lock:
            return self._sessions.get(session_id)

    def list(self) -> list[Session]:
        with self._lock:
            return list(self._sessions.values())

    def close(self, session_id: str) -> bool:
        """Discard everything about a session; in-flight work is invalidated."""
        with self._lock:
            s = self._sessions.pop(session_id, None) if isinstance(session_id, str) else None
        if s is None:
            return False
        with s.lock:
            s.gen_token += 1
            s.key_epoch += 1
            s.cv_text = ""
            s.cv_name = None
            s.title = ""
            s.advert_text = ""
            s.messages = []
            s.redaction_key = None
            s.redaction_model = ""
            s.validation = None
            s.ctx_nonce = ""
            s.ctx_nonce_sig = None
            s.generating = s.validating = s.exporting = False
        return True
