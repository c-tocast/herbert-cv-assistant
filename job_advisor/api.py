"""pywebview JS API for Herbert (see the Python <-> JS contract).

Rules:
- Every public method returns a JSON-serialisable dict and NEVER raises:
  {"ok": False, "error": {"code": ..., "detail": ...}} on failure.
- Internal state uses a leading underscore so pywebview does not expose it.
- Long operations (send/validate/export) run in daemon threads; results are
  pushed to the UI with window.evaluate_js("window.herbert.onEvent(<json>)").
- API keys live only in memory (self._keys) and are never logged or returned.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import sys
import threading
import inspect
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from . import docgen, ingestion, providers, usage as usage_mod, validation
from .anonymisation import find_placeholders, normalise_placeholder
from .rag.kb import KbError, KnowledgeBase
from .session import Message, Session, SessionManager

log = logging.getLogger(__name__)

MAX_ADVERT_CHARS = 50_000
MAX_MESSAGE_CHARS = 20_000
MAX_KEY_CHARS = 512
MAX_ACK_IDS = 500
DEFAULT_PROVIDER = "local"


def _err(code: str, detail: str = "") -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "detail": detail}}


def _ok(**kw: Any) -> dict[str, Any]:
    return {"ok": True, **kw}


def _safe(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        try:
            bad_origin = self._origin_error()
            if bad_origin is not None:
                return bad_origin
            return fn(self, *args, **kwargs)
        except Exception as exc:  # contract: public methods never raise
            code, detail = providers.classify_exception(exc)
            log.error("api.%s failed: %s (%s)", fn.__name__, code, type(exc).__name__)
            return _err(code, detail)

    return wrapper


def config_candidates() -> list[Path]:
    """config.yaml is only read next to the executable (frozen) or the project
    directory, or from %APPDATA%\\Herbert. NEVER from the current directory."""
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
    else:
        base = Path(__file__).resolve().parent.parent
    out = [base / "config.yaml"]
    appdata = os.environ.get("APPDATA")
    if appdata:
        out.append(Path(appdata) / "Herbert" / "config.yaml")
    return out


def _origin_prefix(url: str) -> str:
    """Prefix that identifies the app's own pages (scheme://host:port/ or, for
    file: URLs, the directory of the page)."""
    parts = urlsplit(url)
    if parts.scheme == "file":
        return url[: url.rfind("/") + 1]
    return f"{parts.scheme}://{parts.netloc}/"


def load_config() -> dict[str, Any]:
    """Read non-secret settings (default_provider, anonymisation_model).
    API keys are NEVER read from config."""
    for path in config_candidates():
        try:
            if path.is_file():
                import yaml

                data = yaml.safe_load(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {
                        k: data[k]
                        for k in ("default_provider", "anonymisation_model")
                        if isinstance(data.get(k), str)
                    }
        except Exception as exc:
            log.warning("config.yaml ignored: %s", type(exc).__name__)
    return {}


def detect_lang() -> str:
    """"es" if the Windows (or POSIX) locale starts with es, else "en"."""
    name = ""
    try:
        if sys.platform == "win32":
            import ctypes

            buf = ctypes.create_unicode_buffer(85)
            if ctypes.windll.kernel32.GetUserDefaultLocaleName(buf, 85):
                name = buf.value
        if not name:
            name = os.environ.get("LC_ALL") or os.environ.get("LANG") or ""
    except Exception:
        name = ""
    return "es" if name.lower().startswith("es") else "en"


class Backend:
    """Application logic. NEVER pass this object to pywebview as js_api:
    pywebview resolves JS names with getattr along dotted paths without
    filtering "_" names (webview/util.py get_nested_attribute), which would let
    JS reach private state. Expose make_api_functions(backend) instead."""

    def __init__(self, kb: KnowledgeBase | None = None) -> None:
        self._app_prefix: str | None = None
        self._window: Any = None
        self._manager = SessionManager()
        self._keys: dict[str, str] = {}
        self._lock = threading.Lock()
        cfg = load_config()
        prov = cfg.get("default_provider", DEFAULT_PROVIDER)
        self._default_provider: str = prov if prov in providers.PROVIDERS else DEFAULT_PROVIDER
        self._anon_model: str = cfg.get("anonymisation_model", "")
        self._active_id: str | None = None
        self._maximized = False
        self._spawn: Callable[..., None] = self._spawn_thread
        # Knowledge base (generic notes only). Indexing runs through self._spawn.
        self._kb = kb or KnowledgeBase(
            emit=lambda status: self._emit({"type": "kb", "kb": status}),
            spawn=lambda fn: self._spawn(fn),
        )

    # ------------------------------------------------------------ plumbing
    def _set_window(self, window: Any) -> None:
        self._window = window

    def _pin_origin(self, url: str) -> None:
        """Remember the app's own origin (first valid URL wins)."""
        with self._lock:
            if self._app_prefix is None and isinstance(url, str) and url:
                self._app_prefix = _origin_prefix(url)

    def _same_origin(self, url: Any) -> bool:
        with self._lock:
            prefix = self._app_prefix
        return prefix is None or (isinstance(url, str) and url.startswith(prefix))

    def _origin_error(self) -> dict[str, Any] | None:
        """Origin guard: calls are only honoured while the window shows the
        app's own page. Tolerant when there is no window / no URL API."""
        getter = getattr(self._window, "get_current_url", None)
        if not callable(getter):
            return None
        try:
            url = getter()
        except Exception:
            return _err("internal", "origin")
        if not isinstance(url, str) or not url:
            return _err("internal", "origin") if self._app_prefix is not None else None
        self._pin_origin(url)
        return None if self._same_origin(url) else _err("internal", "origin")

    @staticmethod
    def _spawn_thread(fn: Callable[..., None], *args: Any) -> None:
        threading.Thread(target=fn, args=args, daemon=True).start()

    def _emit(self, evt: dict[str, Any]) -> None:
        window = self._window
        if window is None:
            return
        getter = getattr(window, "get_current_url", None)
        if callable(getter):  # R-02: never push data to a foreign page
            try:
                url = getter()
            except Exception:
                return
            if not isinstance(url, str) or not self._same_origin(url):
                return
        try:
            window.evaluate_js(
                "window.herbert && window.herbert.onEvent(" + json.dumps(evt) + ")"
            )
        except Exception as exc:
            log.warning("evaluate_js failed: %s", type(exc).__name__)

    def _emit_session(self, s: Session) -> None:
        self._emit({"type": "session", "session": s.to_info()})

    def _emit_usage(self, s: Session) -> None:
        self._emit({"type": "usage", "session_id": s.id, "usage": s.usage.to_dict()})

    def _progress_cb(self, s: Session) -> Callable[[int, int], None]:
        """Callback for the anonymisation key build (local model, chunk by chunk)."""
        def cb(done: int, total: int) -> None:
            self._emit({"type": "anon_progress", "session_id": s.id,
                        "done": done, "total": total})
        return cb

    def _emit_error(self, s: Session, code: str, detail: str = "") -> None:
        self._emit({"type": "error", "session_id": s.id,
                    "error": {"code": code, "detail": detail}})

    def _get(self, session_id: Any) -> Session | None:
        return self._manager.get(session_id)

    def _provider_infos(self) -> list[dict[str, Any]]:
        return [
            {"id": p.id, "label": p.label, "cloud": p.cloud,
             "has_key": bool(self._keys.get(p.id)) if p.cloud else True}
            for p in providers.PROVIDERS.values()
        ]

    def _key_for(self, provider_id: str) -> str:
        return self._keys.get(provider_id, "")

    def _check_ready(self, s: Session, need_cv: bool = True) -> dict[str, Any] | None:
        """Return an error dict if the session cannot call a model."""
        if need_cv and not s.cv_text:
            return _err("no_cv")
        if not s.model:
            return _err("no_model")
        info = providers.PROVIDERS.get(s.provider)
        if info is None:
            return _err("model_unavailable", "unknown provider")
        if info.cloud and not self._key_for(s.provider):
            return _err("no_api_key")
        return None

    def _pick_file(self, kind: str, **kw: Any) -> Any:
        import webview

        dialog = getattr(webview, "FileDialog", None)
        const = getattr(dialog, kind) if dialog is not None else getattr(webview, kind + "_DIALOG")
        return self._window.create_file_dialog(const, **kw)

    # window events (called from app_desktop)
    def _on_maximized(self, *_: Any) -> None:
        self._maximized = True
        self._emit({"type": "window", "maximized": True})

    def _on_restored(self, *_: Any) -> None:
        self._maximized = False
        self._emit({"type": "window", "maximized": False})

    # ------------------------------------------------------------ state
    @_safe
    def get_state(self) -> dict[str, Any]:
        sessions = self._manager.list()
        active = self._active_id if self._manager.get(self._active_id) else (
            sessions[0].id if sessions else None
        )
        self._active_id = active
        return _ok(
            sessions=[s.to_info() for s in sessions],
            active_id=active,
            providers=self._provider_infos(),
            anonymisation_model=self._anon_model,
            lang=detect_lang(),
            default_provider=self._default_provider,
        )

    @_safe
    def new_session(self) -> dict[str, Any]:
        s = self._manager.create(self._default_provider)
        s.anonymisation_model = self._anon_model
        self._active_id = s.id
        return _ok(session=s.to_info())

    @_safe
    def close_session(self, session_id: str) -> dict[str, Any]:
        if not self._manager.close(session_id):
            return _err("unknown_session")
        if self._active_id == session_id:
            rest = self._manager.list()
            self._active_id = rest[-1].id if rest else None
        return _ok()

    @_safe
    def get_messages(self, session_id: str) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        with s.lock:
            return _ok(messages=[m.to_dict() for m in s.messages])

    @_safe
    def list_models(self, provider_id: str) -> dict[str, Any]:
        info = providers.PROVIDERS.get(provider_id) if isinstance(provider_id, str) else None
        if info is None:
            return _err("model_unavailable", "unknown provider")
        key = self._key_for(provider_id)
        if info.cloud and not key:
            return _err("no_api_key")
        return _ok(models=providers.list_models(provider_id, key))

    @_safe
    def set_model(self, session_id: str, provider_id: str, model: str) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        if provider_id not in providers.PROVIDERS or not isinstance(model, str) or len(model) > 200:
            return _err("model_unavailable", "invalid provider or model")
        with s.lock:
            s.provider = provider_id
            s.model = model.strip()
        return _ok(session=s.to_info())

    @_safe
    def set_api_key(self, provider_id: str, key: str) -> dict[str, Any]:
        if provider_id not in providers.PROVIDERS or not providers.PROVIDERS[provider_id].cloud:
            return _err("model_unavailable", "unknown provider")
        if not isinstance(key, str) or len(key) > MAX_KEY_CHARS:
            return _err("no_api_key", "invalid key")
        key = key.strip()
        if key:
            self._keys[provider_id] = key
        else:
            self._keys.pop(provider_id, None)
        return _ok()

    @_safe
    def set_anonymisation_model(self, model: str) -> dict[str, Any]:
        if not isinstance(model, str) or len(model) > 200:
            return _err("model_unavailable", "invalid model")
        self._anon_model = model.strip()
        for s in self._manager.list():
            with s.lock:
                s.anonymisation_model = self._anon_model
            s.invalidate_key()
        return _ok()

    # ------------------------------------------------------------ inputs
    @_safe
    def pick_cv(self, session_id: str) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        with s.lock:
            if s.generating or s.validating or s.exporting:
                return _err("busy")
        if self._window is None:
            return _err("internal", "no window")
        result = self._pick_file("OPEN", allow_multiple=False,
                                 file_types=("CV (*.pdf;*.docx)",))
        if not result:
            return _ok(cancelled=True)
        path = result[0] if isinstance(result, (list, tuple)) else result
        name, text = ingestion.read_cv_file(str(path))
        with s.lock:
            # re-check: a generation may have started while the dialog was open
            if s.generating or s.validating or s.exporting:
                return _err("busy")
            s.cv_text = text
            s.cv_name = name
            s.title = Path(name).stem
            s.validation = None
            s.invalidate_key()  # same critical section as the CV change
        warning = "scanned_pdf" if ingestion.needs_scanned_pdf_warning(text) else None
        return _ok(session=s.to_info(), chars=len(text), warning=warning)

    @_safe
    def set_advert(self, session_id: str, text: str) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        if not isinstance(text, str):
            return _err("internal", "invalid text")
        if len(text) > MAX_ADVERT_CHARS:
            return _err("advert_too_long")
        with s.lock:
            s.advert_text = text
        return _ok(session=s.to_info())

    # ------------------------------------------------------------ chat
    @_safe
    def send(self, session_id: str, text: str) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        if not isinstance(text, str) or not text.strip():
            # Empty text has no dedicated contract code: "internal"/"empty".
            return _err("internal", "empty")
        if len(text) > MAX_MESSAGE_CHARS:
            return _err("message_too_long")
        with s.lock:
            if s.generating or s.validating or s.exporting:
                return _err("busy")
            problem = self._check_ready(s)
            if problem:
                return problem
            msg = Message(role="user", content=text)
            s.messages.append(msg)
            s.generating = True
            token = s.bump_token()
            provider, model = s.provider, s.model
        self._emit_session(s)
        self._spawn(self._generate_worker, s, token, provider, model, self._key_for(provider))
        return _ok(message=msg.to_dict())

    def _generate_worker(self, s: Session, token: int, provider: str, model: str, key: str) -> None:
        try:
            reply = providers.generate_reply_full(
                s, provider, model, key, token, kb=self._kb, progress=self._progress_cb(s))
        except Exception as exc:
            code, detail = providers.classify_exception(exc)
            self._emit_usage(s)
            with s.lock:
                if token != s.gen_token:
                    return
                s.generating = False
            self._emit_error(s, code, detail)
            self._emit_session(s)
            return
        self._emit_usage(s)
        with s.lock:
            if token != s.gen_token:
                return  # cancelled or session closed: discard
            msg = Message(role="assistant", content=reply.text, unmatched=reply.unmatched,
                          raw=reply.raw, raw_epoch=reply.raw_epoch)
            s.messages.append(msg)
            s.validation = None
            s.generating = False
        self._emit({"type": "message", "session_id": s.id, "message": msg.to_dict()})
        self._emit_session(s)

    @_safe
    def cancel(self, session_id: str) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        with s.lock:
            s.bump_token()
            s.generating = s.validating = s.exporting = False
        self._emit_session(s)
        return _ok()

    # ------------------------------------------------------------ validation
    @_safe
    def validate(self, session_id: str) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        with s.lock:
            if s.generating or s.validating or s.exporting:
                return _err("busy")
            problem = self._check_ready(s)
            if problem:
                return problem
            draft = s.last_draft()
            if draft is None:
                return _err("validation_failed", "no draft")
            s.validating = True
            token = s.bump_token()
            provider, model = s.provider, s.model
        self._emit_session(s)
        self._spawn(self._validate_worker, s, token, draft, provider, model, self._key_for(provider))
        return _ok()

    def _validate_worker(self, s: Session, token: int, draft: Message,
                         provider: str, model: str, key: str) -> None:
        try:
            result = validation.validate_draft(
                s, draft, provider, model, key, token, progress=self._progress_cb(s))
        except Exception as exc:
            code, _ = providers.classify_exception(exc)
            result = validation.Validation(draft.id, "failed", [], code)
        self._emit_usage(s)
        with s.lock:
            if token != s.gen_token:
                return
            s.validation = result
            s.validating = False
        self._emit({"type": "validation", "session_id": s.id, "validation": result.to_dict()})
        self._emit_session(s)

    @_safe
    def acknowledge(self, session_id: str, item_ids: list[str]) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        if not isinstance(item_ids, (list, tuple)):
            return _err("internal", "invalid item_ids")
        if len(item_ids) > MAX_ACK_IDS:
            return _err("internal", "too many ids")
        ids = {i for i in item_ids if isinstance(i, str)}
        with s.lock:
            v = s.validation
            if v is None:
                return _err("validation_failed", "no validation")
            for item in v.items:
                if item.id in ids:
                    item.acknowledged = True
            result = v.to_dict()
        self._emit_session(s)
        return _ok(validation=result)

    # ------------------------------------------------------------ export
    @_safe
    def export(self, session_id: str, fmt: str) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        if fmt not in ("docx", "pdf"):
            return _err("export_failed", "unsupported format")
        with s.lock:
            if s.generating or s.validating or s.exporting:
                return _err("busy")
            if not s.can_export():
                return _err("export_blocked")
            problem = self._check_ready(s)
            if problem:
                return problem
            draft = s.last_draft()
            assert draft is not None
            s.exporting = True
            token = s.bump_token()
            provider, model = s.provider, s.model
        self._emit_session(s)
        self._spawn(self._export_worker, s, token, draft, fmt, provider, model,
                    self._key_for(provider))
        return _ok()

    def _finish_export(self, s: Session, token: int, ok: bool, path: str | None = None,
                       error: tuple[str, str] | None = None, cancelled: bool = False) -> None:
        self._emit_usage(s)
        with s.lock:
            if token != s.gen_token:
                return
            s.exporting = False
        self._emit({
            "type": "export", "session_id": s.id, "ok": ok, "path": path,
            "error": {"code": error[0], "detail": error[1]} if error else None,
            "cancelled": cancelled,
        })
        self._emit_session(s)

    def _export_worker(self, s: Session, token: int, draft: Message, fmt: str,
                       provider: str, model: str, key: str) -> None:
        try:
            comp = providers.convert_draft_to_json(
                s, provider, model, key, draft.content, token,
                raw=draft.raw, raw_epoch=draft.raw_epoch,
                progress=self._progress_cb(s),
            )
            # SEC-08: the model may only use placeholders present in the draft
            # it was given (anonymised draft) or already unmatched in the draft.
            allowed = {normalise_placeholder(p) for p in draft.unmatched}
            allowed |= {normalise_placeholder(p) for p in find_placeholders(draft.content)}
            for m in comp.sent[1:]:
                allowed |= {normalise_placeholder(p) for p in find_placeholders(m["content"])}
            if any(normalise_placeholder(p) not in allowed for p in find_placeholders(comp.text)):
                self._finish_export(s, token, False,
                                    error=("export_invalid_json", "placeholder not in draft"))
                return
            try:
                doc = docgen.parse_document(comp.text)
            except ValueError:  # pydantic.ValidationError and JSON errors
                self._finish_export(s, token, False, error=("export_invalid_json", ""))
                return
            doc, unmatched = docgen.restore_document(doc, comp.key)
            if any(normalise_placeholder(u) not in allowed for u in unmatched):
                self._finish_export(s, token, False,
                                    error=("export_invalid_json", "unresolved placeholders"))
                return
            # SEC-08: fidelity - the document must not contain content that is
            # not in the approved draft.
            if not validation.document_fidelity(docgen.iter_strings(doc), draft.content):
                self._finish_export(s, token, False,
                                    error=("export_invalid_json", "content not in draft"))
                return
            with s.lock:
                if token != s.gen_token:
                    return
            default = ("cover_letter" if doc.kind == "cover_letter" else "cv") + "." + fmt
            result = self._pick_file(
                "SAVE", save_filename=default,
                file_types=(("Word (*.docx)",) if fmt == "docx" else ("PDF (*.pdf)",)),
            )
            if not result:
                self._finish_export(s, token, True, cancelled=True)
                return
            with s.lock:  # QA-01: cancelled / closed while the dialog was open
                if token != s.gen_token:
                    return
            path = str(result[0] if isinstance(result, (list, tuple)) else result)
            if not path.lower().endswith("." + fmt):
                path += "." + fmt
                if os.path.exists(path):  # the OS dialog never confirmed this name
                    self._finish_export(s, token, False, error=("export_failed", "exists"))
                    return
            try:
                (docgen.write_docx if fmt == "docx" else docgen.write_pdf)(doc, path)
            except Exception as exc:
                self._finish_export(s, token, False,
                                    error=("export_failed", type(exc).__name__))
                return
            self._finish_export(s, token, True, path=path)
        except Exception as exc:
            code, detail = providers.classify_exception(exc)
            self._finish_export(s, token, False, error=(code, detail))

    # ------------------------------------------------------------ usage / budget
    @_safe
    def get_usage(self, session_id: str) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        return _ok(usage=s.usage.to_dict())

    @_safe
    def set_budget(self, session_id: str, usd: float) -> dict[str, Any]:
        s = self._get(session_id)
        if s is None:
            return _err("unknown_session")
        value = usage_mod.valid_budget(usd)
        if value is None:
            return _err("invalid_budget", "0 < usd <= 100")
        s.usage.set_budget(value)
        self._emit_usage(s)
        return _ok(usage=s.usage.to_dict())

    # ------------------------------------------------------------ knowledge base
    @_safe
    def kb_status(self) -> dict[str, Any]:
        return _ok(kb=self._kb.status())

    @_safe
    def kb_add_files(self) -> dict[str, Any]:
        if self._window is None:
            return _err("internal", "no window")
        result = self._pick_file(
            "OPEN", allow_multiple=True, file_types=("Docs (*.md;*.txt;*.pdf;*.docx)",)
        )
        if not result:
            return _ok(cancelled=True)
        paths = [str(p) for p in (result if isinstance(result, (list, tuple)) else [result])]
        try:
            self._kb.add_files(paths)
        except KbError as exc:
            self._kb._set_error(exc.code)
            raise
        self._kb.reindex_async()
        return _ok(kb=self._kb.status())

    @_safe
    def kb_reindex(self) -> dict[str, Any]:
        self._kb.reindex_async()
        return _ok(kb=self._kb.status())

    @_safe
    def kb_clear(self) -> dict[str, Any]:
        self._kb.clear()
        status = self._kb.status()
        self._emit({"type": "kb", "kb": status})
        return _ok(kb=status)

    # ------------------------------------------------------------ window
    @_safe
    def window_minimize(self) -> dict[str, Any]:
        if self._window is not None:
            self._window.minimize()
        return _ok()

    @_safe
    def window_toggle_maximize(self) -> dict[str, Any]:
        if self._window is not None:
            if self._maximized:
                self._window.restore()
            else:
                self._window.maximize()
        return _ok()

    @_safe
    def window_close(self) -> dict[str, Any]:
        if self._window is not None:
            self._window.destroy()
        return _ok()


# ---------------------------------------------------------------------------
# JS exposure (SEC-01)
#
# pywebview 6.2.1 resolves a JS call name with
#   window._functions.get(name) or get_nested_attribute(window._js_api, name)
# where get_nested_attribute walks dotted paths with getattr() and does NOT
# filter names starting with "_" (webview/util.py). Passing the Backend (or any
# facade object / bound methods) as js_api would let JS reach "_keys",
# "_window.gui...", "get_state.__globals__", ... (RCE).
#
# Therefore the app uses js_api=None and registers PLAIN FUNCTIONS with
# window.expose(*make_api_functions(backend)). JS names are then looked up with
# an exact dict.get() on window._functions; "a.b" or "_x" are not keys, and the
# fallback get_nested_attribute(None, ...) returns None. The functions hold the
# backend only in their closure, which JS can never traverse because no
# getattr-walk happens on them.
# Residual risk: any code running inside the page can still call the 24 public
# methods (by design) - hence the origin guard and the app-URL pinning.

PUBLIC_METHODS = (
    "get_state", "new_session", "close_session", "get_messages", "list_models",
    "set_model", "set_api_key", "set_anonymisation_model", "pick_cv", "set_advert",
    "send", "cancel", "validate", "acknowledge", "export",
    "get_usage", "set_budget", "kb_status", "kb_add_files", "kb_reindex", "kb_clear",
    "window_minimize", "window_toggle_maximize", "window_close",
)


def _bind(backend: Backend, name: str) -> Callable[..., dict[str, Any]]:
    method = getattr(backend, name)

    def call(*args: Any) -> dict[str, Any]:
        try:
            return method(*args)
        except TypeError:  # wrong number of arguments from JS
            return _err("internal", "bad arguments")

    call.__name__ = name
    call.__qualname__ = name
    call.__doc__ = None
    call.__signature__ = inspect.signature(method)  # type: ignore[attr-defined]
    return call


def make_api_functions(backend: Backend) -> list[Callable[..., dict[str, Any]]]:
    """The 24 public API functions, for window.expose(); js_api must be None."""
    return [_bind(backend, n) for n in PUBLIC_METHODS]


class _SealedApi:
    """Placeholder js_api: every attribute lookup fails, so pywebview's
    get_nested_attribute(window._js_api, name) fallback can only return None
    (with js_api=None it would resolve NoneType attributes such as
    "__class__.__base__"). Real functions go through window.expose()."""

    __slots__ = ()

    def __getattribute__(self, name: str) -> Any:
        raise AttributeError(name)

    def __dir__(self) -> list[str]:
        return []


def make_js_api() -> object:
    return _SealedApi()
