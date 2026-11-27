"""Local anonymisation: thinking disabled, distinct error codes, progress events."""
from types import SimpleNamespace

import httpx2 as httpx
import openai
import pytest

from job_advisor import anonymisation as an
from job_advisor import providers
from job_advisor.session import Session
from test_api_e2e import env  # noqa: F401  (fixture)

REAL_DETECT = an._local_model_named_entities
_REQ = httpx.Request("POST", "http://127.0.0.1:11434/v1/chat/completions")
GOOD = '{"names": ["Juan Perez", "Acme Corp"], "people": ["Juan Perez"]}'


def _resp(raw):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))])


def _client(create):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _status_error(cls, status, msg="x"):
    return cls(msg, response=httpx.Response(status, request=_REQ), body=None)


def _raiser(exc):
    def create(**kw):
        raise exc
    return create


# ------------------------------------------------------------ thinking disabled

def test_reasoning_effort_none_sent_with_json_and_temperature():
    calls = []

    def create(**kw):
        calls.append(kw)
        return _resp(GOOD)

    names, people = an._detect_chunk(_client(create), "texto", "qwen3:8b")
    assert names == ["Juan Perez", "Acme Corp"] and people == ["Juan Perez"]
    assert len(calls) == 1
    assert calls[0]["extra_body"] == {"reasoning_effort": "none"}
    assert calls[0]["temperature"] == 0
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_bad_request_retries_once_without_reasoning_effort():
    calls = []

    def create(**kw):
        calls.append(kw)
        if "extra_body" in kw:
            raise _status_error(openai.BadRequestError, 400, "does not support thinking")
        return _resp(GOOD)

    names, _ = an._detect_chunk(_client(create), "texto", "llama3")
    assert names == ["Juan Perez", "Acme Corp"]
    assert len(calls) == 2
    assert "extra_body" not in calls[1]
    assert calls[1]["response_format"] == {"type": "json_object"} and calls[1]["temperature"] == 0


def test_bad_request_on_retry_is_fail_closed_not_a_loop():
    calls = []

    def create(**kw):
        calls.append(kw)
        raise _status_error(openai.BadRequestError, 400)

    with pytest.raises(an.AnonymisationFailed):
        an._detect_chunk(_client(create), "texto", "m")
    assert len(calls) == 2


def test_chunk_timeout_is_180(monkeypatch):
    seen = []

    def fake_client(timeout=60.0):
        seen.append(timeout)
        return _client(lambda **k: _resp(GOOD))

    monkeypatch.setattr(an, "_local_client", fake_client)
    REAL_DETECT("text", "m")
    assert seen == [180.0]


# ------------------------------------------------------------ error mapping

@pytest.mark.parametrize("exc,cls,code", [
    (openai.APITimeoutError(request=_REQ), an.LocalModelTimeout, "local_model_timeout"),
    (openai.APIConnectionError(request=_REQ), an.LocalModelUnavailable, "local_model_unavailable"),
    (_status_error(openai.NotFoundError, 404), an.LocalModelUnavailable, "local_model_unavailable"),
    (_status_error(openai.InternalServerError, 500), an.AnonymisationFailed, "anonymisation_failed"),
])
def test_exception_mapping(exc, cls, code):
    with pytest.raises(an.LocalModelUnavailable) as ei:
        an._detect_chunk(_client(_raiser(exc)), "texto", "m")
    assert type(ei.value) is cls
    assert providers.classify_exception(ei.value)[0] == code


@pytest.mark.parametrize("raw", ["not json", '{"x": 1}', ""])
def test_invalid_json_maps_to_anonymisation_failed(raw):
    with pytest.raises(an.AnonymisationFailed) as ei:
        an._detect_chunk(_client(lambda **k: _resp(raw)), "texto", "m")
    assert providers.classify_exception(ei.value)[0] == "anonymisation_failed"


def test_no_person_in_long_cv_maps_to_anonymisation_failed(monkeypatch):
    monkeypatch.setattr(an, "_local_model_named_entities", lambda t, m, progress=None: [])
    with pytest.raises(an.AnonymisationFailed):
        an.build_key("lorem ipsum dolor " * 400, "qwen")


def test_codes_registered():
    assert {"local_model_timeout", "anonymisation_failed", "local_model_unavailable"} <= providers.ERROR_CODES


# ------------------------------------------------------------ progress

def test_progress_order_and_total(monkeypatch):
    monkeypatch.setattr(an, "_local_client", lambda timeout=60.0: _client(lambda **k: _resp(GOOD)))
    got = []
    REAL_DETECT("x" * 5000, "m", lambda d, t: got.append((d, t)))
    total = got[0][1]
    assert total > 3
    assert got == [(i, total) for i in range(total + 1)]


def test_failing_progress_callback_does_not_break_detection(monkeypatch):
    monkeypatch.setattr(an, "_local_client", lambda timeout=60.0: _client(lambda **k: _resp(GOOD)))

    def bad(d, t):
        raise RuntimeError("ui gone")

    assert REAL_DETECT("text", "m", bad) == ["Juan Perez", "Acme Corp"]


def test_progress_not_called_when_key_cached(monkeypatch):
    from conftest import CV, NAMES

    def detect(t, m, progress=None):
        if progress:
            progress(0, 1)
            progress(1, 1)
        return list(NAMES)

    monkeypatch.setattr(an, "_local_model_named_entities", detect)
    s = Session(provider="groq", model="m", cv_text=CV, anonymisation_model="q")
    got = []
    providers.ensure_redaction_key(s, progress=lambda d, t: got.append((d, t)))
    assert got == [(0, 1), (1, 1)]
    providers.ensure_redaction_key(s, progress=lambda d, t: got.append((d, t)))
    assert got == [(0, 1), (1, 1)]  # cached: nothing new


# ------------------------------------------------------------ through the Api

def _start(api):
    sid = api.new_session()["session"]["id"]
    api.pick_cv(sid)
    api.set_model(sid, "groq", "m")
    api.set_api_key("groq", "k")
    return sid


def _real_detection(monkeypatch, create):
    monkeypatch.setattr(an, "_local_model_named_entities", REAL_DETECT)
    monkeypatch.setattr(an, "_local_client", lambda timeout=60.0: _client(create))


def test_api_emits_anon_progress_once(env, monkeypatch):
    api, win, client, out = env
    _real_detection(monkeypatch, lambda **k: _resp(GOOD))
    sid = _start(api)
    assert api.send(sid, "hi")["ok"]
    win.wait("message")
    prog = [e for e in win.events if e["type"] == "anon_progress"]
    assert prog and all(set(e) == {"type", "session_id", "done", "total"} for e in prog)
    assert all(e["session_id"] == sid for e in prog)
    total = prog[0]["total"]
    assert [e["done"] for e in prog] == list(range(total + 1))
    assert all(e["total"] == total for e in prog)
    n_before = len(win.events)
    assert api.send(sid, "again")["ok"]
    win.wait("message", after=n_before)
    assert [e for e in win.events[n_before:] if e["type"] == "anon_progress"] == []  # cached key


@pytest.mark.parametrize("exc,code", [
    (openai.APITimeoutError(request=_REQ), "local_model_timeout"),
    (openai.APIConnectionError(request=_REQ), "local_model_unavailable"),
    (_status_error(openai.NotFoundError, 404), "local_model_unavailable"),
])
def test_api_chat_error_codes_and_nothing_sent(env, monkeypatch, exc, code):
    api, win, client, out = env
    _real_detection(monkeypatch, _raiser(exc))
    sid = _start(api)
    assert api.send(sid, "hi")["ok"]
    assert win.wait("error")["error"]["code"] == code
    assert client.calls == []  # nothing reached the cloud


def test_api_invalid_json_chat_code_and_nothing_sent(env, monkeypatch):
    api, win, client, out = env
    _real_detection(monkeypatch, lambda **k: _resp("garbage"))
    sid = _start(api)
    assert api.send(sid, "hi")["ok"]
    assert win.wait("error")["error"]["code"] == "anonymisation_failed"
    assert client.calls == []


def test_validation_and_export_events_carry_new_codes(env, monkeypatch):
    api, win, client, out = env
    sid = _start(api)
    assert api.send(sid, "hi")["ok"]
    win.wait("message")
    n_cloud = len(client.calls)
    s = api._get(sid)
    with s.lock:  # force a key rebuild, now failing with a timeout
        s.redaction_key = None
    _real_detection(monkeypatch, _raiser(openai.APITimeoutError(request=_REQ)))
    n = len(win.events)
    assert api.validate(sid)["ok"]
    v = win.wait("validation", after=n)["validation"]
    assert v["status"] == "failed" and v["detail"] == "local_model_timeout"
    monkeypatch.setattr(type(s), "can_export", lambda self: True)
    n = len(win.events)
    assert api.export(sid, "docx")["ok"]
    e = win.wait("export", after=n)
    assert e["ok"] is False and e["error"]["code"] == "local_model_timeout"
    assert len(client.calls) == n_cloud  # no further cloud call
