"""Provider abstraction, routing and the single outbound privacy gate.

Local, Groq and Gemini speak the OpenAI-compatible dialect; Anthropic uses
the official `anthropic` SDK (Messages API, no compat shim).

Provider          base_url / kind
Local (Ollama)    http://127.0.0.1:11434/v1        (openai)
Groq              https://api.groq.com/openai/v1   (openai)
Google Gemini     https://generativelanguage.googleapis.com/v1beta/openai/  (openai)
Anthropic         https://api.anthropic.com        (anthropic)

PRIVACY: everything sent to a cloud provider (chat, validator, export JSON
conversion) MUST go through outbound_messages(). History is kept in clear in
local memory; anonymisation happens on the way out with the session's cached
key. Responses are restored with restore_text().

num_ctx: NOT sent to any provider. Ollama's OpenAI-compatible endpoint has no
way to set the context size (extra_body={"options": {"num_ctx": N}} is not part
of that API and is ignored), and Groq/Gemini do not take it. To enlarge the
context for local models use OLLAMA_CONTEXT_LENGTH or a Modelfile with num_ctx.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import anthropic
import openai
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

import httpx2

from . import anonymisation
from .prompts import (
    EXPORT_SYSTEM_PROMPT,
    build_context_message,
    build_export_message,
    build_reference_block,
    full_system_prompt,
    new_nonce,
)
from .session import Message, Session
from .usage import BudgetExceeded

log = logging.getLogger(__name__)

ERROR_CODES = frozenset({
    "rate_limit", "model_unavailable", "connection", "local_model_unavailable",
    "local_model_timeout", "anonymisation_failed",
    "no_cv", "no_model", "no_api_key", "busy", "unknown_session",
    "file_too_large", "unsupported_file", "extraction_failed", "advert_too_long",
    "message_too_long", "validation_failed", "export_blocked",
    "export_invalid_json", "export_failed", "internal", "pii_leak_blocked",
    "budget_exceeded", "invalid_budget", "kb_unsupported_file", "kb_too_large",
    "kb_failed", "embed_model_unavailable", "refusal",
})

ANTHROPIC_MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"]
ANTHROPIC_CHEAP_MODEL = "claude-haiku-5-5"  # validator / export conversion
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = frozenset({"claude-sonnet-5-5", "claude-opus-5-5"})
# Output limits and reasoning effort per task (thinking is adaptive, never
# configured explicitly: budget_tokens / "disabled" both return 400).
TASK_PARAMS = {
    "chat": {"effort": "medium", "max_tokens": 16000},
    "validator": {"effort": "low", "max_tokens": 8000},
    "export": {"effort": "low", "max_tokens": 8000},
}


class ProviderError(Exception):
    """Provider failure carrying a contract error code. detail is safe to show
    (never contains keys or CV text)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    base_url: str
    cloud: bool
    json_object: bool  # supports response_format={"type": "json_object"}
    kind: str = "openai"  # "openai" (compatible dialect) | "anthropic" (official SDK)


PROVIDERS: dict[str, Provider] = {
    "local": Provider("local", "Local (Ollama)", "http://127.0.0.1:11434/v1", False, True),
    "groq": Provider("groq", "Groq", "https://api.groq.com/openai/v1", True, False),
    "google": Provider(
        "google", "Google Gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai/", True, True,
    ),
    "anthropic": Provider(
        "anthropic", "Anthropic (Claude)", "https://api.anthropic.com", True, False, "anthropic"
    ),
}


def is_anthropic(provider_id: str) -> bool:
    return PROVIDERS[provider_id].kind == "anthropic"


def task_model(provider_id: str, model: str, task: str) -> str:
    """Model for a task: validator and export conversion run on Haiku whenever
    the provider is Anthropic; every other case keeps the session's model."""
    if is_anthropic(provider_id) and task in ("validator", "export"):
        return ANTHROPIC_CHEAP_MODEL
    return model


# Chat calls: long timeout, NO retries (a retry after a timeout could bill the
# same generation twice behind the budget's back). Validator / export keep 2.
CHAT_TIMEOUT = 600.0
CHAT_MAX_RETRIES = 0
DEFAULT_ANTHROPIC_RETRIES = 2

_ENV_PREFIXES = ("ANTHROPIC_", "OPENAI_")
_build_env_lock = threading.Lock()


def scrub_provider_env() -> list[str]:
    """Remove ANTHROPIC_* / OPENAI_* variables from os.environ (called at start
    of app_desktop.main). Returns the removed NAMES (never the values)."""
    names = [k for k in list(os.environ) if k.upper().startswith(_ENV_PREFIXES)]
    for k in names:
        os.environ.pop(k, None)
    return names


# SEC-15 / SEC-18 / SEC-19: ONE shared httpx client per SDK for every cloud
# request (thread-safe, connection pooling): no environment proxies, no
# SSL_CERT_FILE / SSL_CERT_DIR, no redirects. An explicit transport is needed
# because the SDKs build their own proxy mounts from the environment otherwise.
# Corporate proxies are intentionally NOT supported.
ANTHROPIC_HTTP_CLIENT = anthropic.DefaultHttpxClient(
    trust_env=False, follow_redirects=False,
    transport=httpx2.HTTPTransport(trust_env=False),
)
OPENAI_CLOUD_HTTP_CLIENT = openai.DefaultHttpxClient(
    trust_env=False, follow_redirects=False,
    transport=httpx2.HTTPTransport(trust_env=False),
)


def _anthropic_client(api_key: str, timeout: float, max_retries: int):
    """SEC-01: fixed base_url, no env proxies, no OpenTelemetry, and the SDK's
    environment reads (ANTHROPIC_BASE_URL / ANTHROPIC_CUSTOM_HEADERS / profile /
    federation variables) are hidden while the client is constructed, so the
    client does not depend on the process environment having been scrubbed."""
    if not api_key:
        raise ProviderError("no_api_key")
    http_client = ANTHROPIC_HTTP_CLIENT
    with _build_env_lock:
        hidden = {k: v for k, v in os.environ.items() if k.upper().startswith("ANTHROPIC_")}
        for k in hidden:
            os.environ.pop(k, None)
        try:
            return anthropic.Anthropic(
                api_key=api_key,
                base_url=PROVIDERS["anthropic"].base_url,
                http_client=http_client,
                open_telemetry={"traces": False, "propagation": False},
                max_retries=max_retries,
                timeout=timeout,
            )
        finally:
            os.environ.update(hidden)


def build_client(provider_id: str, api_key: str, timeout: float = 120.0,
                 max_retries: int | None = None):
    info = PROVIDERS[provider_id]
    if info.kind == "anthropic":
        return _anthropic_client(
            api_key, timeout, DEFAULT_ANTHROPIC_RETRIES if max_retries is None else max_retries)
    # Never go through environment proxies / certificate variables.
    kwargs: dict = {"http_client": (
        OPENAI_CLOUD_HTTP_CLIENT if info.cloud else anonymisation.OLLAMA_HTTP_CLIENT)}
    return OpenAI(
        base_url=info.base_url,
        api_key=api_key or "ollama",
        timeout=timeout,
        max_retries=1 if max_retries is None else max_retries,
        **kwargs,
    )


def classify_exception(exc: BaseException) -> tuple[str, str]:
    """Translate any exception into (contract error code, safe detail)."""
    if isinstance(exc, (ProviderError,)):
        return exc.code, exc.detail
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code in ERROR_CODES:
        return code, str(getattr(exc, "detail", "") or "")
    if isinstance(exc, anonymisation.LocalModelUnavailable):
        # LocalModelTimeout / AnonymisationFailed refine the code; always fail-closed.
        return exc.code, "anonymisation model: " + exc.code
    if isinstance(exc, (RateLimitError, anthropic.RateLimitError)):
        return "rate_limit", ""
    if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return "no_api_key", "invalid key"
    if isinstance(exc, (anthropic.NotFoundError, anthropic.BadRequestError)):
        return "model_unavailable", f"HTTP {exc.status_code}"
    if isinstance(exc, (APITimeoutError, APIConnectionError,
                        anthropic.APITimeoutError, anthropic.APIConnectionError)):
        return "connection", ""
    if isinstance(exc, anthropic.APIStatusError):  # includes 5xx / overloaded (529)
        if exc.status_code in (401, 403):
            return "no_api_key", "invalid key"
        if exc.status_code in (400, 404):
            return "model_unavailable", f"HTTP {exc.status_code}"
        if exc.status_code == 429:
            return "rate_limit", ""
        return "connection", f"HTTP {exc.status_code}"
    if isinstance(exc, APIStatusError):
        if exc.status_code in (401, 403):
            return "no_api_key", "invalid key"
        if exc.status_code in (400, 404):
            return "model_unavailable", f"HTTP {exc.status_code}"
        if exc.status_code == 429:
            return "rate_limit", ""
        return "connection", f"HTTP {exc.status_code}"
    return "internal", type(exc).__name__


# ------------------------------------------------------------------ privacy gate

class StaleSession(ProviderError):
    """The session changed (CV replaced, cancelled, closed) while preparing a
    call; nothing is sent."""

    def __init__(self) -> None:
        super().__init__("internal", "session changed")


@dataclass
class CallContext:
    """Consistent snapshot of the session taken in ONE critical section."""

    cv_text: str
    epoch: int
    token: int
    advert: str
    history: list[dict[str, str]]
    clarifications: str


@dataclass
class Completion:
    text: str  # raw model text (placeholders NOT restored)
    key: dict[str, str]  # snapshot of the key used to anonymise (empty: local)
    sent: list[dict[str, str]]  # exact payload sent
    usage: dict[str, int] = field(default_factory=dict)  # input/output/cache_read/cache_write
    model: str = ""  # model actually used (validator/export: Haiku on Anthropic)


def usable_raw(session: Session, msg: Message) -> str | None:
    """N-01: the model's raw (placeholder) text of an assistant message, if it
    belongs to the session's CURRENT key epoch; otherwise None (the caller then
    re-anonymises the restored content and the final leak check decides)."""
    with session.lock:
        if msg.raw is not None and msg.raw_epoch is not None and msg.raw_epoch == session.key_epoch:
            return msg.raw
    return None


def snapshot(session: Session, token: int | None = None, cloud: bool = True) -> CallContext:
    """cloud=True: assistant turns are taken from m.raw when it is valid for the
    current key epoch (never re-sending restored values). cloud=False (local
    provider): always the clear content."""
    with session.lock:
        history = [
            {
                "role": m.role,
                "content": (usable_raw(session, m) if cloud and m.role == "assistant" else None)
                or m.content,
            }
            for m in session.messages
            if m.role in ("user", "assistant")
        ]
        return CallContext(
            cv_text=session.cv_text,
            epoch=session.key_epoch,
            token=session.gen_token if token is None else token,
            advert=session.advert_text,
            history=history,
            clarifications="\n".join(h["content"] for h in history if h["role"] == "user"),
        )


def ensure_redaction_key(
    session: Session, cv_text: str | None = None, epoch: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, str]:
    """Return the session's anonymisation key, computing it once (first cloud
    use after loading the CV) and caching it. The key is built ONLY from the
    given cv_text/epoch; if the epoch changed before or after the build
    (CV replaced / session closed / model changed) StaleSession is raised."""
    with session.key_lock:
        with session.lock:
            if cv_text is None or epoch is None:
                cv_text, epoch = session.cv_text, session.key_epoch
            if session.key_epoch != epoch:
                raise StaleSession()
            if session.redaction_key is not None:
                return session.redaction_key
            model = session.anonymisation_model
        resolved = model or anonymisation.default_anonymisation_model()
        key = (anonymisation.build_key(cv_text, resolved) if progress is None
               else anonymisation.build_key(cv_text, resolved, progress))
        with session.lock:
            if session.key_epoch != epoch:
                raise StaleSession()
            session.redaction_key = key
            session.redaction_model = resolved
            return key


def _known_system_prompts() -> frozenset[str]:
    return frozenset({full_system_prompt(), EXPORT_SYSTEM_PROMPT})


REDACTED_TOKEN = "[REDACTED]"


def _anonymise_kb_prefix(prefix: str, key: dict[str, str]) -> str:
    """SEC-04: anonymise KB snippet text WITHOUT enriching the session key. Known
    values map to their existing placeholders; any value that only the regexes
    find in the snippet (new e-mail, phone...) is masked as [REDACTED] instead
    of getting a placeholder. A copy of the key is used, and the copy's new
    entries are masked, so the session key (and its numbering) is untouched and
    a placeholder echoed by the model can never be restored to snippet data."""
    scratch = dict(key)
    text = anonymisation.anonymise_text(prefix, scratch)
    for ph in scratch:
        if ph not in key:
            text = text.replace(ph, REDACTED_TOKEN)
    return text


def _anonymise(
    session: Session, provider_id: str, messages: list[dict[str, str]], ctx: CallContext,
    kb_prefix_len: int = 0, progress: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, str]], dict[str, str]]:
    info = PROVIDERS[provider_id]
    if not info.cloud:
        return [{"role": m["role"], "content": m["content"]} for m in messages], {}
    # SEC-13: "system" messages skip anonymisation, so only the app's own
    # constant prompts may use that role.
    known = _known_system_prompts()
    for m in messages:
        if m["role"] == "system" and m["content"] not in known:
            raise ProviderError("pii_leak_blocked", "unexpected system message")
    key = ensure_redaction_key(session, ctx.cv_text, ctx.epoch, progress)
    last = len(messages) - 1
    with session.key_lock:
        out = []
        for i, m in enumerate(messages):
            if m["role"] == "system":
                content = m["content"]
            elif kb_prefix_len and i == last and m["role"] == "user":
                content = (_anonymise_kb_prefix(m["content"][:kb_prefix_len], key)
                           + anonymisation.anonymise_text(m["content"][kb_prefix_len:], key))
            else:
                content = anonymisation.anonymise_text(m["content"], key)
            out.append({"role": m["role"], "content": content})
        # N-01 layer 3 (fail-closed): nothing leaves if a known value survived
        # anonymisation (glued/nested/split/odd-cased/accent-variant leftovers).
        for m in out:
            if m["role"] != "system" and anonymisation.key_value_leak(m["content"], key):
                raise ProviderError("pii_leak_blocked", "known personal data survived anonymisation")
        return out, dict(key)


def outbound_messages(
    session: Session,
    provider_id: str,
    messages: list[dict[str, str]],
    ctx: CallContext | None = None,
) -> list[dict[str, str]]:
    """THE single exit point for provider payloads.

    cloud: every message content is anonymised with the session key (known
    values longest-first, case-insensitive, plus regexes which add new entries
    to the same key). local: original text.
    """
    return _anonymise(session, provider_id, messages, ctx or snapshot(session))[0]


def restore_with(provider_id: str, text: str, key: dict[str, str]) -> tuple[str, list[str]]:
    """Restore a provider response with the key snapshot used to send. Local: identity."""
    if not PROVIDERS[provider_id].cloud:
        return text, []
    return anonymisation.restore(text, key)


# ------------------------------------------------------------------ LLM calls

_OPENAI_ERRORS = (RateLimitError, APIStatusError, APITimeoutError, APIConnectionError)
_ANTHROPIC_ERRORS = (anthropic.APIError,)
_EPHEMERAL = {"type": "ephemeral"}


def _text_of(response) -> str:
    """Concatenation of the response's `text` blocks ONLY (thinking, fallback
    and any other block types are ignored)."""
    parts = []
    for block in getattr(response, "content", None) or []:
        if getattr(block, "type", None) == "text" and isinstance(getattr(block, "text", None), str):
            parts.append(block.text)
    return "".join(parts)


def build_anthropic_request(
    payload: list[dict[str, str]], model: str, effort: str, max_tokens: int,
    cache_index: int | None = None,
) -> dict:
    """OpenAI-style (already anonymised) messages -> Messages API kwargs.

    role=system -> top-level `system` (list of text blocks); user/assistant ->
    `messages`. Cache layout (<= 4 breakpoints, prefix order system, skills,
    context, history, new turn): ephemeral breakpoint on the LAST system block,
    on the context message (payload[cache_index]) and the top-level automatic
    breakpoint for the growing conversation. No timestamps or per-request values
    precede the cached prefix. Thinking is adaptive (never sent explicitly)."""
    system: list[dict] = []
    messages: list[dict] = []
    for i, m in enumerate(payload):
        if m["role"] == "system":
            system.append({"type": "text", "text": m["content"]})
        elif cache_index is not None and i == cache_index:
            messages.append({"role": m["role"], "content": [
                {"type": "text", "text": m["content"], "cache_control": dict(_EPHEMERAL)}]})
        else:
            messages.append({"role": m["role"], "content": m["content"]})
    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
        "output_config": {"effort": effort},
    }
    if system:
        if cache_index is not None:
            system[-1]["cache_control"] = dict(_EPHEMERAL)
        kwargs["system"] = system
    if cache_index is not None:
        kwargs["cache_control"] = dict(_EPHEMERAL)
    return kwargs


def _call_anthropic(client, kwargs: dict):
    """Claude Sonnet/Opus: beta endpoint with server-side refusal fallbacks
    (`fallbacks="default"`, beta server-side-fallback-2026-07-01). Haiku has no
    server-side fallback: plain Messages API."""
    if kwargs["model"] in FALLBACK_MODELS:
        return client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
    return client.messages.create(**kwargs)


def complete(
    session: Session,
    provider_id: str,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    *,
    json_mode: bool = False,
    ctx: CallContext | None = None,
    task: str = "chat",
    cache_index: int | None = None,
    kb_prefix_len: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> Completion:
    """Send messages (through the outbound gate) and return the RAW response
    plus the key snapshot used. Raises ProviderError / LocalModelUnavailable.

    task: "chat" | "validator" | "export" (effort / max_tokens; Anthropic runs
    validator and export on Haiku). cache_index: index in `messages` of the
    context block that gets its own prompt-cache breakpoint (Anthropic only)."""
    ctx = ctx or snapshot(session)
    info = PROVIDERS[provider_id]
    anth = info.kind == "anthropic"
    if anth:
        model = task_model(provider_id, model, task)
        # Budget gate 1: already spent (before any anonymisation work).
        if not session.usage.check(model, 0):
            raise ProviderError("budget_exceeded", "session budget reached")
    payload, key = _anonymise(session, provider_id, messages, ctx, kb_prefix_len, progress)
    if anth:
        return _complete_anthropic(
            session, provider_id, model, api_key, payload, key, ctx, task, cache_index)
    with session.lock:  # last check before touching the network
        if session.gen_token != ctx.token or session.key_epoch != ctx.epoch:
            raise StaleSession()
    if task == "chat" and not info.cloud:
        # Local chat keeps thinking enabled (draft quality): a long prompt on a
        # thinking model can take several minutes, so use the long timeout and
        # never retry (a retry would regenerate from scratch).
        client = build_client(provider_id, api_key, CHAT_TIMEOUT, CHAT_MAX_RETRIES)
    else:
        client = build_client(provider_id, api_key)
    kwargs = {"model": model, "messages": payload, "temperature": 0}
    if json_mode and info.json_object:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        response = client.chat.completions.create(**kwargs)
        text = response.choices[0].message.content or ""
    except _OPENAI_ERRORS as exc:
        code, detail = classify_exception(exc)
        raise ProviderError(code, detail) from None
    used = session.usage.add(provider_id, model, getattr(response, "usage", None), priced=False)
    return Completion(text, key, payload, used, model)


def _complete_anthropic(
    session: Session, provider_id: str, model: str, api_key: str,
    payload: list[dict[str, str]], key: dict[str, str], ctx: CallContext,
    task: str, cache_index: int | None,
) -> Completion:
    params = TASK_PARAMS.get(task, TASK_PARAMS["export"])
    # SEC-03: reserve the worst case (estimated input + max_tokens of output)
    # atomically BEFORE the request, release it in `finally` once the real cost
    # is booked (or the call failed). Parallel calls therefore cannot overspend.
    chars = sum(len(m["content"]) for m in payload)
    try:
        reserved = session.usage.reserve(
            model, chars, params["max_tokens"], fallback=model in FALLBACK_MODELS)
    except BudgetExceeded:
        raise ProviderError("budget_exceeded", "estimated cost exceeds the session budget") from None
    try:
        with session.lock:  # last check before touching the network
            if session.gen_token != ctx.token or session.key_epoch != ctx.epoch:
                raise StaleSession()
        if task == "chat":
            client = build_client(provider_id, api_key, CHAT_TIMEOUT, CHAT_MAX_RETRIES)
        else:
            client = build_client(provider_id, api_key)
        kwargs = build_anthropic_request(
            payload, model, params["effort"], params["max_tokens"],
            cache_index if task == "chat" else None,
        )
        try:
            response = _call_anthropic(client, kwargs)
        except _ANTHROPIC_ERRORS as exc:
            if isinstance(exc, (anthropic.APITimeoutError, anthropic.APIConnectionError)):
                # SEC-16: the request may have been generated and billed with
                # no usage report; book the conservative reserved estimate.
                session.usage.book_estimate(reserved)
            code, detail = classify_exception(exc)
            raise ProviderError(code, detail) from None
        used = session.usage.add_response(provider_id, model, response)
        if getattr(response, "stop_reason", None) == "refusal":
            raise ProviderError("refusal", "the model declined the request")
        return Completion(_text_of(response), key, payload, used, model)
    finally:
        session.usage.release(reserved)


@dataclass
class Reply:
    text: str  # restored text (shown to the user)
    unmatched: list[str]
    raw: str | None  # raw model output (placeholders); None for local
    raw_epoch: int | None  # key epoch the raw output belongs to; None for local


KB_QUERY_ADVERT_CHARS = 500


def kb_snippets(kb, cloud: bool, ctx: CallContext) -> list[tuple[str, str]]:
    """Reference snippets for the last user turn. The query is built LOCALLY
    from the user message + the first ~500 chars of the advert (never sent to
    the cloud as such); any failure just yields no snippets."""
    if kb is None or not ctx.history or ctx.history[-1]["role"] != "user":
        return []
    query = ctx.history[-1]["content"] + "\n" + ctx.advert[:KB_QUERY_ADVERT_CHARS]
    try:
        return list(kb.search(query, 4 if cloud else 2))
    except Exception as exc:  # the chat never fails because of the KB
        log.warning("kb search failed: %s", type(exc).__name__)
        return []


def generate_reply_full(
    session: Session, provider_id: str, model: str, api_key: str, token: int | None = None,
    kb=None, progress: Callable[[int, int], None] | None = None,
) -> Reply:
    """Generate the assistant reply for the session's current history.

    Prefix order (stable for the prompt cache): system (+skills), context (CV +
    advert, session-stable nonce), history, new turn. KB snippets go at the start
    of the LAST user turn only (anonymised like any user text)."""
    cloud = PROVIDERS[provider_id].cloud
    ctx = snapshot(session, token, cloud=cloud)
    history = list(ctx.history)
    snippets = kb_snippets(kb, cloud, ctx)
    nonce = session.context_nonce(ctx.cv_text, ctx.advert)

    def build(with_snippets: bool) -> tuple[list[dict[str, str]], int]:
        hist = list(history)
        prefix_len = 0
        if with_snippets:
            block = build_reference_block(snippets, new_nonce()) + "\n\nUSER MESSAGE:\n"
            prefix_len = len(block)
            hist[-1] = {"role": "user", "content": block + hist[-1]["content"]}
        return [
            {"role": "system", "content": full_system_prompt()},
            {"role": "user", "content": build_context_message(ctx.cv_text, ctx.advert, nonce)},
            *hist,
        ], prefix_len

    messages, prefix_len = build(bool(snippets))
    try:
        comp = complete(session, provider_id, model, api_key, messages, ctx=ctx,
                        task="chat", cache_index=1, kb_prefix_len=prefix_len, progress=progress)
    except ProviderError as exc:
        if exc.code != "pii_leak_blocked" or not snippets:
            raise
        # SEC-04: a KB snippet tripped the leak check; retry ONCE without them.
        messages, _ = build(False)
        comp = complete(session, provider_id, model, api_key, messages, ctx=ctx,
                        task="chat", cache_index=1)
    text, unmatched = restore_with(provider_id, comp.text, comp.key)
    return Reply(text, unmatched, comp.text if cloud else None, ctx.epoch if cloud else None)


def generate_reply(
    session: Session, provider_id: str, model: str, api_key: str, token: int | None = None,
    kb=None,
) -> tuple[str, list[str]]:
    """Returns (restored_text, unmatched_placeholders)."""
    r = generate_reply_full(session, provider_id, model, api_key, token, kb)
    return r.text, r.unmatched


def convert_draft_to_json(
    session: Session, provider_id: str, model: str, api_key: str, draft: str,
    token: int | None = None, *, raw: str | None = None, raw_epoch: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Completion:
    """Dedicated export prompt: approved draft -> JSON (raw, placeholders not
    restored; docgen restores per field). N-01: for cloud calls the draft's raw
    model text is sent instead of the restored one when raw_epoch matches the
    session's current key epoch. On Anthropic this runs on Haiku, effort low,
    and the text is parsed as JSON (messages.parse was not used: the document
    schema is a root-level union, which structured outputs cannot express)."""
    cloud = PROVIDERS[provider_id].cloud
    ctx = snapshot(session, token, cloud=cloud)
    if cloud and raw is not None and raw_epoch is not None and raw_epoch == ctx.epoch:
        draft = raw
    messages = [
        {"role": "system", "content": EXPORT_SYSTEM_PROMPT},
        {"role": "user", "content": build_export_message(draft)},
    ]
    return complete(session, provider_id, model, api_key, messages, json_mode=True,
                    ctx=ctx, task="export", progress=progress)


def list_models(provider_id: str, api_key: str) -> list[str]:
    if PROVIDERS[provider_id].kind == "anthropic":
        if not api_key:
            raise ProviderError("no_api_key")
        return list(ANTHROPIC_MODELS)  # fixed list, default first; no network
    client = build_client(provider_id, api_key, timeout=15.0)
    try:
        return sorted(m.id for m in client.models.list().data)
    except _OPENAI_ERRORS as exc:
        code, detail = classify_exception(exc)
        raise ProviderError(code, detail) from None
