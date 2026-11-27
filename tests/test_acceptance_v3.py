"""Acceptance tests for Herbert v3.

Acceptance criteria 1-10. Everything is offline: the Anthropic, OpenAI and
Ollama (embeddings / anonymisation) clients are replaced by fakes. Known product
defects are marked xfail(strict=True) so the suite stays green and flips loudly
when the defect is fixed.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest

from job_advisor import anonymisation, docgen, ingestion, prompts, providers, skills_loader, usage
from job_advisor.api import PUBLIC_METHODS, Backend, make_api_functions
from job_advisor.rag import embeddings
from job_advisor.rag import kb as kbmod
from job_advisor.rag.kb import KbError, KnowledgeBase
from job_advisor.session import Message, Session, Validation
from conftest import CV, NAMES, PII, verdicts_reply
from test_v3 import (
    DOCS, FakeAnthropic, FakeEmbedClient, RecordingKb, Win, _resp, _usage,
    verdicts_reply_anthropic,
)

ROOT = Path(__file__).resolve().parent.parent
SECRET = "sk-ant-api03-SECRETKEYSECRETKEY0123456789abcdef"
ADVERT = "Backend developer at Initech. Python and SQL."
DRAFT_TAIL = " led a team of five developers.\nI built payment systems."


# ------------------------------------------------------------------ helpers

def _name_ph(s: Session) -> str:
    return next(k for k, v in s.redaction_key.items() if v == "Juan Perez")


class Router(FakeAnthropic):
    """Fake Anthropic that answers chat / validator / export differently."""

    def __init__(self, session_ref, **kw):
        super().__init__(**kw)
        self.session_ref = session_ref
        self.reply = self._route

    def _route(self, kw):
        s = self.session_ref[0]
        system = kw.get("system")
        if system and system[0]["text"] == prompts.EXPORT_SYSTEM_PROMPT:
            ph = _name_ph(s)
            return json.dumps({"kind": "cover_letter", "paragraphs": [
                ph + " led a team of five developers.", "I built payment systems."]})
        if not system:  # validator: one prompt, no system
            return verdicts_reply_anthropic()(kw)
        return _name_ph(s) + DRAFT_TAIL


def make_backend(tmp_path, monkeypatch, client=None, picked=()):
    monkeypatch.setattr(embeddings, "make_client", lambda timeout=60.0: FakeEmbedClient())
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", lambda t, m, progress=None: list(NAMES))
    ref = [None]
    client = client or Router(ref)
    if isinstance(client, Router):
        client.session_ref = ref
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    b = Backend(kb=None)
    b._kb.root = tmp_path / "kb"
    b._spawn = lambda fn, *a: fn(*a)
    b._window = Win(picked=picked)
    sid = b.new_session()["session"]["id"]
    s = b._get(sid)
    s.cv_text, s.advert_text, s.anonymisation_model = CV, ADVERT, "qwen-test"
    b.set_api_key("anthropic", SECRET)
    b.set_model(sid, "anthropic", "claude-sonnet-5-5")
    ref[0] = s
    return b, sid, s, client


@pytest.fixture
def be(tmp_path, monkeypatch):
    return make_backend(tmp_path, monkeypatch)


def deep(obj):
    """Every dict key and string in a nested structure."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from deep(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from deep(v)
    elif isinstance(obj, str):
        yield obj


def cc_positions(kw):
    out = []
    if "cache_control" in kw:
        out.append("top")
    for i, b in enumerate(kw.get("system", [])):
        if "cache_control" in b:
            out.append(f"system[{i}]")
    for j, m in enumerate(kw["messages"]):
        if isinstance(m["content"], list):
            out += [f"messages[{j}]" for b in m["content"] if "cache_control" in b]
    return out


def flow_to_exportable(b, sid, s):
    """chat -> validate -> ok, leaving the session exportable."""
    assert b.send(sid, "Write a cover letter for Initech")["ok"]
    assert b.validate(sid)["ok"]
    assert s.validation is not None and s.validation.status == "ok", s.validation
    assert s.can_export()


# ================================================================== 1. privacy

def test_c1_all_three_tasks_anonymised_end_to_end(be):
    b, sid, s, client = be
    flow_to_exportable(b, sid, s)
    out = Path(b._kb.root).parent / "out.docx"
    b._window.picked = (str(out),)
    assert b.export(sid, "docx")["ok"]
    assert [e for e in b._window.of("export")][-1]["ok"] is True, b._window.of("export")
    assert len(client.calls) == 3
    low = client.sent_text().lower()
    for v in PII:
        assert v.lower() not in low, v
    assert "[[PII:" in client.sent_text()
    # the final document was restored with the real value
    assert out.exists() and "Juan Perez" in "\n".join(
        p.text for p in __import__("docx").Document(out).paragraphs)
    # chat answer shown to the user is restored
    msg = [m for m in s.messages if m.role == "assistant"][-1]
    assert msg.content.startswith("Juan Perez led") and msg.raw.startswith("[[PII:")


@pytest.fixture
def ollama_down(monkeypatch):
    def down(t, m, progress=None):
        raise anonymisation.LocalModelUnavailable("down")
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", down)


def _arm_draft(s, validated=False):
    d = Message(role="assistant", content="Juan Perez led a team of five developers.")
    s.messages.append(Message(role="user", content="hi"))
    s.messages.append(d)
    if validated:
        s.validation = Validation(d.id, "ok", [])
    return d


def test_c1_fail_closed_ollama_down_chat_validate_export(be, ollama_down):
    b, sid, s, client = be
    assert b.send(sid, "Write a letter")["ok"]
    assert b._window.of("error")[-1]["error"]["code"] == "local_model_unavailable"
    assert client.calls == []
    # validator
    _arm_draft(s)
    assert b.validate(sid)["ok"]
    v = b._window.of("validation")[-1]["validation"]
    assert v["status"] == "failed" and v["detail"] == "local_model_unavailable"
    assert client.calls == [] and not s.can_export()
    # export
    s.validation = Validation(s.last_draft().id, "ok", [])
    assert b.export(sid, "docx")["ok"]
    ev = b._window.of("export")[-1]
    assert ev["ok"] is False and ev["error"]["code"] == "local_model_unavailable"
    assert client.calls == [] and not s.exporting and not s.generating


def test_c1_pii_leak_blocked_when_anonymiser_misses_value(be, monkeypatch):
    """Anonymiser bug simulated (identity); the final key-value leak gate must
    block chat, validator and export before any network call."""
    b, sid, s, client = be
    monkeypatch.setattr(anonymisation, "anonymise_text", lambda text, key: text)
    assert b.send(sid, "My email juan.perez@example.com")["ok"]
    assert b._window.of("error")[-1]["error"]["code"] == "pii_leak_blocked"
    _arm_draft(s)
    b.validate(sid)
    assert b._window.of("validation")[-1]["validation"]["detail"] == "pii_leak_blocked"
    s.validation = Validation(s.last_draft().id, "ok", [])
    b.export(sid, "docx")
    ev = b._window.of("export")[-1]
    assert ev["ok"] is False and ev["error"]["code"] == "pii_leak_blocked"
    assert client.calls == []


def test_c1_response_restored_with_request_key_snapshot(monkeypatch, tmp_path):
    ref = [None]
    s = Session(provider="anthropic", model="claude-sonnet-5-5", cv_text=CV,
                anonymisation_model="qwen-test")
    s.messages.append(Message(role="user", content="Write a letter"))
    ref[0] = s
    client = FakeAnthropic()
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", lambda t, m, progress=None: list(NAMES))

    def reply(kw):
        ph = _name_ph(s)
        s.invalidate_key()  # CV / model changed while the request was in flight
        s.redaction_key = {ph: "Mallory"}  # the NEW key maps the same placeholder elsewhere
        return "Dear " + ph

    client.reply = reply
    r = providers.generate_reply_full(s, "anthropic", "claude-sonnet-5-5", "k")
    assert r.text == "Dear Juan Perez"  # old snapshot, never the new key
    assert r.raw_epoch != s.key_epoch  # stored raw is flagged stale for next turn


def test_c1_glued_or_foreign_placeholders_not_restored_anthropic(anth_s):
    s, client = anth_s
    client.reply = lambda kw: f"A {_name_ph(s)}x B [[PII:NAME:9999]] C"
    r = providers.generate_reply_full(s, "anthropic", "claude-sonnet-5-5", "k")
    assert "Juan Perez" not in r.text
    assert "[[PII:NAME:9999]]" in r.unmatched


@pytest.fixture
def anth_s(monkeypatch):
    client = FakeAnthropic()
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", lambda t, m, progress=None: list(NAMES))
    s = Session(provider="anthropic", model="claude-sonnet-5-5", cv_text=CV, advert_text=ADVERT,
                anonymisation_model="qwen-test")
    s.messages.append(Message(role="user", content="Write a cover letter. I am Juan Perez, 612345678."))
    return s, client


def test_c1_other_pii_classes_never_reach_anthropic(anth_s):
    s, client = anth_s
    s.cv_text += "\nCalle Mayor 12, 28013 Madrid\nDNI 12345678Z\nlinkedin.com/in/juanperez"
    s.messages[-1].content += " Reach me on juan.perez@example.com or +34 612 345 678."
    providers.generate_reply(s, "anthropic", "claude-sonnet-5-5", "k")
    sent = client.sent_text()
    for v in ("Calle Mayor", "28013", "12345678Z", "juan.perez@example.com", "612 345 678",
              "Juan Perez", "Acme Corp", "Universidad Norte"):
        assert v not in sent, v


# ================================================================== 2. API key secrecy

def test_c2_key_never_in_events_errors_logs_state(be, caplog):
    b, sid, s, client = be
    caplog.set_level(logging.DEBUG)
    leaky = [
        anthropic.AuthenticationError(f"invalid x-api-key {SECRET}", response=_resp(401),
                                      body={"error": {"message": SECRET}}),
        anthropic.APIStatusError(f"boom {SECRET}", response=_resp(529), body=None),
        RuntimeError(f"unexpected {SECRET}"),
        anthropic.RateLimitError(SECRET, response=_resp(429), body=None),
    ]
    results = []
    for exc in leaky:
        client.exc = exc
        results.append(b.send(sid, "hello"))
        b.validate  # noqa: B018
        s.messages.append(Message(role="assistant", content="Juan Perez led a team of five developers."))
        results.append(b.validate(sid))
        s.validation = Validation(s.last_draft().id, "ok", [])
        results.append(b.export(sid, "docx"))
    client.exc = None
    results += [b.get_state(), b.get_usage(sid), b.get_messages(sid), b.list_models("anthropic"),
                b.set_api_key("anthropic", SECRET), b.set_budget(sid, 1), b.kb_status(),
                b.set_model(sid, "anthropic", "claude-opus-5-5"), b.new_session()]
    blob = json.dumps(results) + json.dumps(b._window.events) + caplog.text
    assert SECRET not in blob and "SECRETKEY" not in blob
    # raw error events carry only safe codes / details
    codes = {e["error"]["code"] for e in b._window.of("error")}
    assert codes <= {"no_api_key", "connection", "internal", "rate_limit"}
    # has_key is a boolean, never the key
    assert all(isinstance(p["has_key"], bool) for p in b.get_state()["providers"])
    # the key is only handed to build_client, never put in a request payload
    assert all(SECRET not in json.dumps(kw, default=str) for _, kw in client.calls)


def test_c2_key_not_in_validation_or_export_failures(be, caplog):
    b, sid, s, client = be
    caplog.set_level(logging.DEBUG)
    flow_to_exportable(b, sid, s)
    client.exc = RuntimeError(SECRET)
    b.export(sid, "docx")
    blob = json.dumps(b._window.events) + caplog.text
    assert SECRET not in blob


def test_c2_clearing_key(be):
    b, sid, s, client = be
    assert b.set_api_key("anthropic", "")["ok"]
    assert b.send(sid, "hi")["error"]["code"] == "no_api_key"
    assert b.set_api_key("anthropic", "x" * 600)["error"]["code"] == "no_api_key"  # too long
    assert b.set_api_key("anthropic", None)["error"]["code"] == "no_api_key"


# ================================================================== 3. prompt structure

def test_c3_three_turns_prefix_byte_identical_and_breakpoints(be):
    b, sid, s, client = be
    kb_calls = iter([[("T1", "note one about cover letters")], [("T2", "another note")], []])
    b._kb = SimpleNamespace(search=lambda q, k: next(kb_calls))
    for text in ("first request", "make it shorter, email ana@example.org", "third"):
        assert b.send(sid, text)["ok"]
    assert len(client.calls) == 3
    kws = [kw for _, kw in client.calls]
    enc = lambda o: json.dumps(o, sort_keys=True).encode()  # noqa: E731
    assert len({enc(k["system"]) for k in kws}) == 1
    assert len({enc(k["messages"][0]) for k in kws}) == 1
    for kw in kws:
        pos = cc_positions(kw)
        assert sorted(pos) == sorted(["top", f"system[{len(kw['system']) - 1}]", "messages[0]"])
        assert len(pos) <= 4
        assert kw["system"][-1]["cache_control"] == {"type": "ephemeral"}
        assert kw["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert "USER CV:" in kw["messages"][0]["content"][0]["text"] and "Initech" in kw["messages"][0]["content"][0]["text"]
        assert "REFERENCE NOTES" not in json.dumps(kw["system"])
        # KB only in the LAST user turn
        for m in kw["messages"][:-1]:
            assert "REFERENCE NOTES" not in json.dumps(m["content"])
    assert "REFERENCE NOTES" in kws[0]["messages"][-1]["content"]
    assert "REFERENCE NOTES" in kws[1]["messages"][-1]["content"]
    assert "REFERENCE NOTES" not in kws[2]["messages"][-1]["content"]  # miss -> nothing injected
    # growing history: previous turns are stable prefixes (no snippets rewritten into them)
    assert kws[2]["messages"][1]["content"] == "first request"
    assert kws[1]["messages"][1]["content"] == "first request"
    assert "ana@example.org" not in client.sent_text()


def test_c3_system_has_no_volatile_values():
    a = prompts.full_system_prompt()
    time.sleep(0.01)
    assert a == prompts.full_system_prompt()
    assert not re.search(r"\b20\d\d-\d\d-\d\d\b|\d{2}:\d{2}:\d{2}|uuid|nonce", a, re.I)


def test_c3_validator_and_export_have_no_breakpoints(be):
    b, sid, s, client = be
    flow_to_exportable(b, sid, s)
    b._window.picked = (str(Path(b._kb.root).parent / "o.docx"),)
    b.export(sid, "docx")
    for _, kw in client.calls[1:]:
        assert all(p.startswith("system[") for p in cc_positions(kw))  # at most the static system block
        assert "cache_control" not in kw  # no automatic breakpoint on one-shot tasks
        assert all(isinstance(m["content"], str) for m in kw["messages"])


# ================================================================== 4. models / effort / forbidden params

@pytest.mark.parametrize("chat_model", ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"])
def test_c4_models_effort_and_forbidden_params(tmp_path, monkeypatch, chat_model):
    b, sid, s, client = make_backend(tmp_path, monkeypatch)
    b.set_model(sid, "anthropic", chat_model)
    flow_to_exportable(b, sid, s)
    b._window.picked = (str(tmp_path / "o.docx"),)
    assert b.export(sid, "docx")["ok"]
    (c, chat), (v_ep, val), (e_ep, exp) = client.calls
    assert chat["model"] == chat_model and chat["output_config"] == {"effort": "medium"}
    assert val["model"] == exp["model"] == "claude-haiku-5-5"
    assert val["output_config"] == exp["output_config"] == {"effort": "low"}
    assert v_ep == e_ep == "messages"
    for _, kw in client.calls:
        text = json.dumps(kw, default=str)
        for forbidden in ("thinking", "budget_tokens", "temperature", "top_p", "top_k"):
            assert forbidden not in set(deep(kw)) and f'"{forbidden}"' not in text
        assert set(kw) <= {"model", "max_tokens", "messages", "system", "output_config",
                           "cache_control", "betas", "fallbacks"}
        assert kw["max_tokens"] in (16000, 8000)


# ================================================================== 5. usage / budget

SONNET_CHAT = (1000 * 2.0 + 500 * 10.0 + 2000 * 0.10 + 1000 * 2.0 * 1.25) / 1e6   # 0.0097
HAIKU_CALL = (1000 * 0.10 + 500 * 0.50 + 2000 * 0.10 * 0.1 + 1000 * 0.10 * 1.25) / 1e6  # 0.000495


def test_c5_usage_event_after_each_task_and_cost_math(tmp_path, monkeypatch):
    ref = [None]
    client = Router(ref, usage_=_usage(1000, 500, 2000, 1000))
    b, sid, s, client = make_backend(tmp_path, monkeypatch, client)
    assert b.send(sid, "Write a cover letter")["ok"]
    ev = b._window.of("usage")
    assert len(ev) == 1 and ev[0]["session_id"] == sid
    assert ev[0]["usage"]["cost_usd"] == pytest.approx(SONNET_CHAT, abs=1e-6)
    assert b.validate(sid)["ok"]
    assert len(b._window.of("usage")) == 2
    assert b._window.of("usage")[-1]["usage"]["cost_usd"] == pytest.approx(SONNET_CHAT + HAIKU_CALL, abs=1e-6)
    b._window.picked = (str(tmp_path / "o.docx"),)
    assert b.export(sid, "docx")["ok"]
    last = b._window.of("usage")[-1]["usage"]
    assert len(b._window.of("usage")) == 3
    assert last["cost_usd"] == pytest.approx(SONNET_CHAT + 2 * HAIKU_CALL, abs=1e-6)
    assert (last["input_tokens"], last["output_tokens"]) == (3000, 1500)
    assert (last["cache_read_tokens"], last["cache_write_tokens"]) == (6000, 3000)
    assert last["requests"] == 3 and last["provider"] == "anthropic"
    assert b.get_usage(sid)["usage"] == last
    assert set(last) == {"input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
                         "cost_usd", "budget_usd", "requests", "provider"}


@pytest.mark.parametrize("model,expected", [
    ("claude-sonnet-5-5", (1000 * 2 + 500 * 10 + 2000 * 0.10 + 1000 * 2.5) / 1e6),
    ("claude-haiku-5-5", (1000 * 0.1 + 500 * 0.5 + 2000 * 0.01 + 1000 * 0.125) / 1e6),
    ("claude-opus-5-5", (1000 * 4 + 500 * 20 + 2000 * 0.20 + 1000 * 5.0) / 1e6),
    ("claude-unknown-9", (1000 * 4 + 500 * 20 + 2000 * 0.20 + 1000 * 5.0) / 1e6),
])
def test_c5_price_table_independent_check(model, expected):
    assert usage.cost_usd(model, _usage(1000, 500, 2000, 1000)) == pytest.approx(expected)
    assert usage.cost_usd(model, None) == 0.0
    assert usage.cost_usd(model, {"input_tokens": -5, "output_tokens": "x", "cache_read_input_tokens": True}) == 0.0


def test_c5_budget_blocks_before_any_network_call_all_tasks(be):
    b, sid, s, client = be
    flow_to_exportable(b, sid, s)
    n = len(client.calls)
    assert b.set_budget(sid, 0.0001)["ok"]  # budget below what is already spent
    assert s.usage.cost_usd if hasattr(s.usage, "cost_usd") else s.usage.cost > 0
    assert b.send(sid, "again")["ok"]
    assert b._window.of("error")[-1]["error"]["code"] == "budget_exceeded"
    s.messages.append(Message(role="assistant", content="Juan Perez led a team of five developers."))
    assert b.validate(sid)["ok"]
    assert b._window.of("validation")[-1]["validation"]["detail"] == "budget_exceeded"
    s.validation = Validation(s.last_draft().id, "ok", [])
    assert b.export(sid, "docx")["ok"]
    ev = b._window.of("export")[-1]
    assert ev["ok"] is False and ev["error"]["code"] == "budget_exceeded"
    assert len(client.calls) == n  # nothing went out
    assert s.generating is False and s.validating is False and s.exporting is False


def test_c5_budget_gate_precedes_anonymisation_work(be, monkeypatch):
    b, sid, s, client = be
    s.usage.cost = 1.0  # already above 0.50
    called = []
    monkeypatch.setattr(anonymisation, "_local_model_named_entities",
                        lambda t, m, progress=None: called.append(1) or list(NAMES))
    b.send(sid, "hi")
    assert b._window.of("error")[-1]["error"]["code"] == "budget_exceeded"
    assert called == [] and client.calls == []


def test_c5_budget_validation(be):
    b, sid, s, client = be
    for bad in (0, -0.01, 100.0001, 101, "5", "0.5", None, True, False, [], {}, float("nan"),
                float("inf"), float("-inf")):
        r = b.set_budget(sid, bad)
        assert r["ok"] is False and r["error"]["code"] == "invalid_budget", bad
    assert s.usage.budget_usd == 0.50  # untouched by invalid attempts
    for good in (0.01, 1, 99.99, 100, 100.0):
        assert b.set_budget(sid, good)["usage"]["budget_usd"] == float(good)
    assert b.set_budget("nope", 1)["error"]["code"] == "unknown_session"
    assert b._window.of("usage")[-1]["usage"]["budget_usd"] == 100.0


def test_c5_budget_huge_int_is_invalid_budget(be):
    b, sid, s, client = be
    assert b.set_budget(sid, 10 ** 400)["error"]["code"] == "invalid_budget"


def test_c5_raising_budget_unblocks(be):
    b, sid, s, client = be
    s.usage.cost = 0.6
    b.send(sid, "hi")
    assert b._window.of("error")[-1]["error"]["code"] == "budget_exceeded"
    b.set_budget(sid, 5)
    assert b.send(sid, "hi again")["ok"] and b._window.of("message")


def test_c5_usage_in_state_new_session_and_session_events(be):
    b, sid, s, client = be
    keys = {"input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
            "cost_usd", "budget_usd", "requests", "provider"}
    assert set(b.get_state()["sessions"][0]["usage"]) == keys
    assert set(b.new_session()["session"]["usage"]) == keys
    assert set(b.set_model(sid, "anthropic", "claude-opus-5-5")["session"]["usage"]) == keys
    assert set(b.set_advert(sid, "x")["session"]["usage"]) == keys
    b.send(sid, "hello")
    sessions = b._window.of("session")
    assert sessions and all(set(e["session"]["usage"]) == keys for e in sessions)
    assert sessions[-1]["session"]["usage"]["requests"] == 1
    assert b.new_session()["session"]["usage"]["budget_usd"] == 0.5
    assert b.new_session()["session"]["usage"]["requests"] == 0


def test_c5_usage_counted_on_refusal_and_error_paths(be):
    b, sid, s, client = be
    client.stop_reason = "refusal"
    b.send(sid, "hi")
    assert b._window.of("error")[-1]["error"]["code"] == "refusal"
    assert b._window.of("usage")[-1]["usage"]["requests"] == 1  # billed + reported
    assert b._window.of("usage")[-1]["usage"]["cost_usd"] > 0


def test_c5_non_anthropic_cost_zero_and_unaffected_by_budget(tmp_path, monkeypatch, fake_client):
    b, sid, s, _ = make_backend(tmp_path, monkeypatch, fake_client)
    s.usage.cost = 99
    b.set_api_key("groq", "gk")
    b.set_model(sid, "groq", "m")
    b.send(sid, "hi")
    assert b._window.of("message")
    assert b._window.of("usage")[-1]["usage"]["cost_usd"] == 99  # unchanged: no cost added


# ================================================================== 6. KB

@pytest.fixture
def real_kb(tmp_path, monkeypatch):
    client = FakeEmbedClient()
    monkeypatch.setattr(embeddings, "make_client", lambda timeout=60.0: client)
    base = KnowledgeBase(tmp_path / "kbx", spawn=lambda fn: fn())
    base.client = client
    return base


def _add(base, tmp_path, files):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    paths = []
    for name, data in files.items():
        p = src / name
        p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        paths.append(str(p))
    return base.add_files(paths)


def test_c6_conftest_isolates_kb_root(tmp_path):
    appdata = os.environ.get("APPDATA", "")
    root = kbmod.default_root()
    assert "kbroot" in str(root) and (not appdata or not str(root).startswith(appdata))
    assert Backend()._kb.root == root
    assert KnowledgeBase().root == root


def test_c6_kb_events_and_api_surface(tmp_path, monkeypatch):
    b, sid, s, client = make_backend(tmp_path, monkeypatch)
    f = tmp_path / "n.md"
    f.write_text(DOCS["salary.md"], encoding="utf-8")
    b._window = Win(picked=str(f))  # a bare str, not a list
    r = b.kb_add_files()
    assert r["ok"] and r["kb"]["docs"] == 1 and set(r["kb"]) == {
        "path", "docs", "chunks", "indexing", "embed_model", "embed_available", "last_error"}
    assert b._window.of("kb")[0]["kb"]["indexing"] is True
    assert b._window.of("kb")[-1]["kb"]["indexing"] is False and b._window.of("kb")[-1]["kb"]["chunks"] >= 1
    n = len(b._window.of("kb"))
    assert b.kb_reindex()["ok"] and len(b._window.of("kb")) > n
    n = len(b._window.of("kb"))
    assert b.kb_clear()["kb"]["docs"] == 0 and len(b._window.of("kb")) == n + 1
    assert b.kb_status()["kb"]["chunks"] == 0


def test_c6_kb_add_files_no_window_and_multi(tmp_path, monkeypatch):
    b, *_ = make_backend(tmp_path, monkeypatch)
    f1, f2 = tmp_path / "a.md", tmp_path / "b.txt"
    f1.write_text(DOCS["salary.md"]), f2.write_text(DOCS["ats.md"])
    b._window = Win(picked=[str(f1), str(f2)])
    assert b.kb_add_files()["kb"]["docs"] == 2
    b._window = None
    assert b.kb_add_files()["ok"] is False


def test_c6_kb_clear_wipes_everything_even_foreign_files(real_kb, tmp_path):
    _add(real_kb, tmp_path, {"a.md": DOCS["salary.md"]})
    real_kb.index_now()
    (real_kb.root / "stray.bin").write_bytes(b"x")
    real_kb.clear()
    assert not list(real_kb.root.iterdir()) and real_kb.status()["docs"] == 0
    real_kb.clear()  # idempotent
    KnowledgeBase(tmp_path / "does-not-exist").clear()


def test_c6_kb_clear_during_indexing_does_not_resurrect(tmp_path, monkeypatch):
    base = KnowledgeBase(tmp_path / "kbr", spawn=lambda fn: fn())

    class Client(FakeEmbedClient):
        def _create(self, model, input):
            base.clear()  # user clicks "clear" while the embedding runs
            return super()._create(model, input)

    monkeypatch.setattr(embeddings, "make_client", lambda timeout=60.0: Client())
    _add(base, tmp_path, {"a.md": DOCS["salary.md"]})
    base.index_now()
    st = base.status()
    assert st["docs"] == 0 and st["chunks"] == 0
    assert not (base.index_dir).exists()


def test_c6_bm25_fallback_and_status_via_chat(tmp_path, monkeypatch):
    b, sid, s, client = make_backend(tmp_path, monkeypatch)
    monkeypatch.setattr(embeddings, "make_client",
                        lambda timeout=60.0: FakeEmbedClient(fail=embeddings.EmbeddingUnavailable("x")))
    paths = []
    for name, body in DOCS.items():  # BM25 needs a few documents for a meaningful IDF
        f = tmp_path / name
        f.write_text(body, encoding="utf-8")
        paths.append(str(f))
    b._window = Win(picked=paths)
    b.kb_add_files()
    st = b.kb_status()["kb"]
    assert st["embed_available"] is False and st["last_error"] == "embed_model_unavailable" and st["chunks"] >= 1
    assert b.send(sid, "write a cover letter for the role with achievements and motivation")["ok"]
    sent = client.calls[-1][1]["messages"][-1]["content"]
    assert "REFERENCE NOTES" in sent and "Cover letters" in sent  # BM25 still serves snippets
    assert b._window.of("message")  # chat unaffected


def test_c6_embedding_matrix_garbage_is_unavailable():
    class C:
        def __init__(self, data):
            self.embeddings = SimpleNamespace(create=lambda model, input: SimpleNamespace(data=data(input)))

    ok = lambda input: [SimpleNamespace(index=i, embedding=[1.0, 0.0]) for i in range(len(input))]  # noqa: E731
    assert embeddings.embed_texts(["a"], client=C(ok)).shape == (1, 2)
    bad = [
        lambda input: [SimpleNamespace(index=0, embedding=[float("nan"), 1.0])] * len(input),
        lambda input: [],  # wrong count
        lambda input: [SimpleNamespace(index=i, embedding=[1.0, 2.0] if i else [1.0]) for i in range(len(input))],
        lambda input: [SimpleNamespace(index=0, embedding="abc")] * len(input),
    ]
    for data in bad:
        with pytest.raises(embeddings.EmbeddingUnavailable):
            embeddings.embed_texts(["a", "b"], client=C(data))


def test_c6_malformed_documents_do_not_crash_and_good_ones_survive(real_kb, tmp_path):
    _add(real_kb, tmp_path, {
        "ok.md": DOCS["salary.md"],
        "broken.pdf": b"%PDF-1.4 not really a pdf \x00\xff\xfe",
        "broken.docx": b"PK\x03\x04garbage",
        "empty.md": b"",
        "binary.txt": bytes(range(256)) * 50,
    })
    real_kb.index_now()
    st = real_kb.status()
    assert st["docs"] == 5 and st["chunks"] >= 1
    assert st["last_error"] == "kb_failed" and st["indexing"] is False
    assert real_kb.search("negotiate salary with market data and total compensation", 4)


def test_c6_huge_files_rejected(real_kb, tmp_path, monkeypatch):
    big = tmp_path / "big.md"
    big.write_bytes(b"x" * (kbmod.MAX_FILE_BYTES + 1))
    with pytest.raises(KbError) as e:
        real_kb.add_files([str(big)])
    assert e.value.code == "kb_too_large"
    assert not real_kb.docs_dir.exists() or not list(real_kb.docs_dir.glob("*"))
    # a file that grew on disk after being added is rejected at indexing time
    _add(real_kb, tmp_path, {"g.md": "hi there"})
    (real_kb.docs_dir / "g.md").write_bytes(b"y" * (kbmod.MAX_FILE_BYTES + 5))
    real_kb.index_now()
    assert real_kb.status()["last_error"] == "kb_too_large" and real_kb.status()["chunks"] == 0
    # via the API
    for name, code in (("big.md", "kb_too_large"), ("x.exe", "kb_unsupported_file"),
                       ("noext", "kb_unsupported_file"), ("a.md.exe", "kb_unsupported_file")):
        p = tmp_path / name
        p.write_bytes(b"x" * (kbmod.MAX_FILE_BYTES + 1) if name == "big.md" else b"x")
        b = Backend(kb=real_kb)
        b._window = Win(picked=(str(p),))
        r = b.kb_add_files()
        assert r["ok"] is False and r["error"]["code"] == code, name


def test_c6_directory_or_missing_path_is_kb_failed(real_kb, tmp_path):
    d = tmp_path / "folder.md"
    d.mkdir()
    with pytest.raises(KbError) as e:
        real_kb.add_files([str(d)])
    assert e.value.code == "kb_failed"
    with pytest.raises(KbError) as e:
        real_kb.add_files([str(tmp_path / "ghost.md")])
    assert e.value.code == "kb_failed"


def test_c6_sanitise_name_strips_ads_colon():
    assert ":" not in kbmod.sanitise_name("evil.md:stream")


@pytest.mark.parametrize("name", [
    "../../evil.md", "..\\..\\evil.md", "C:\\Windows\\evil.md", "evil.md.",
    "evil .md", "COM1.md", "a" * 400 + ".md", "ev\x00il.md", "ünï.md", "<>|?*.md",
])
def test_c6_stored_names_stay_inside_docs_dir(real_kb, tmp_path, name):
    src = tmp_path / "s.md"
    src.write_text("hello world")
    try:
        stored = real_kb.add_files([str(src)])  # sanitise is applied to the source's own name
    except KbError:
        stored = []
    clean = kbmod.sanitise_name(name)
    assert "/" not in clean and "\\" not in clean and ":" not in clean and "\x00" not in clean
    assert (real_kb.docs_dir / clean).resolve().parent == real_kb.docs_dir.resolve()
    assert len(clean) < 100 and clean.split(".")[0].upper() not in ("CON", "PRN", "AUX", "NUL", "COM1")
    for sname in stored:
        assert (real_kb.docs_dir / sname).resolve().parent == real_kb.docs_dir.resolve()


def test_c6_snippet_total_never_exceeds_3000_and_miss_injects_nothing(real_kb, tmp_path):
    files = {f"g{i}.md": "# Guide %d\n\n" % i + ("cover letter achievements motivation role company. " * 120)
             for i in range(2)}
    for i in range(15):  # filler on other topics so that BM25 IDF is meaningful
        files[f"f{i}.md"] = f"# Filler {i}\n\n" + " ".join(f"topic{i}word{j} extra{i}x{j}" for j in range(90))
    _add(real_kb, tmp_path, files)
    real_kb.index_now()
    for q in ("cover letter achievements motivation", "cover letter achievements motivation " * 60):
        hits = real_kb.search(q, 50)
        assert hits and sum(len(t) + len(x) for t, x in hits) <= 3000
        block = prompts.build_reference_block(hits, "abc")
        assert len(block) < 3000 + 900  # fence + notes overhead stays small
    assert real_kb.search("quantum chromodynamics lattice gauge", 4) == []
    assert real_kb.search("", 4) == [] and real_kb.search("   ", 4) == []
    assert real_kb.search("cover letter", 0) == []


def test_c6_retrieval_miss_injects_nothing(anth_s):
    s, client = anth_s
    providers.generate_reply(s, "anthropic", "claude-sonnet-5-5", "k", kb=RecordingKb([]))
    last = client.kw["messages"][-1]["content"]
    assert last == "Write a cover letter. I am Juan Perez, 612345678." or "[[PII:" in last
    assert "REFERENCE NOTES" not in client.sent_text()
    assert "USER MESSAGE:" not in client.sent_text()


def test_c6_kb_never_stores_cv_or_advert_or_chat(tmp_path, monkeypatch):
    b, sid, s, client = make_backend(tmp_path, monkeypatch)
    f = tmp_path / "n.md"
    f.write_text(DOCS["cover_letters.md"], encoding="utf-8")
    b._window = Win(picked=(str(f),))
    b.kb_add_files()
    s.advert_text = "UNIQUE-ADVERT-MARKER-77 " + ADVERT
    s.cv_text = CV + "\nUNIQUE-CV-MARKER-55"
    assert b.send(sid, "UNIQUE-CHAT-MARKER-99 write a cover letter with achievements")["ok"]
    b.kb_reindex()
    blob = b""
    for p in b._kb.root.rglob("*"):
        if p.is_file():
            blob += p.read_bytes()
    assert blob
    for marker in (b"UNIQUE-ADVERT-MARKER-77", b"UNIQUE-CV-MARKER-55", b"UNIQUE-CHAT-MARKER-99",
                   b"Juan Perez", b"612345678", SECRET.encode()):
        assert marker not in blob, marker
    # and the KB never feeds the CV
    assert "UNIQUE" not in "".join(m for m in [CV])


def test_c6_kb_source_has_no_cv_path():
    tree = ast.parse((ROOT / "job_advisor" / "rag" / "kb.py").read_text(encoding="utf-8"))
    idents = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    idents |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    idents |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args + n.kwonlyargs}
    assert not {i for i in idents if "cv" in i.lower() or "advert" in i.lower() or i == "Session"}
    mods = {getattr(n, "module", None) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any(m and "session" in m for m in mods)


def test_c6_kb_query_built_locally_and_never_sent_to_cloud(anth_s):
    s, client = anth_s
    rec = RecordingKb([("T", "generic tip")])
    s.advert_text = "ADVERT " * 300
    providers.generate_reply(s, "anthropic", "claude-sonnet-5-5", "k", kb=rec)
    query, k = rec.calls[0]
    assert k == 4 and len(query) <= len(s.messages[-1].content) + 1 + providers.KB_QUERY_ADVERT_CHARS
    assert query not in client.sent_text()


# ================================================================== 7. skills loader

def test_c7_loader_ignores_home_claude_dir(tmp_path, monkeypatch):
    evil = tmp_path / "home" / ".agents" / "skills" / "evil"
    evil.mkdir(parents=True)
    (evil / "SKILL.md").write_text("EVIL-SKILL-MARKER", encoding="utf-8")
    (tmp_path / "home" / ".agents" / "skills_runtime").mkdir()
    (tmp_path / "home" / ".agents" / "skills_runtime" / "x.md").write_text("EVIL-MARKER-2")
    for var in ("HOME", "USERPROFILE", "APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / "home")
    (tmp_path / "home" / "skills_runtime").mkdir()
    (tmp_path / "home" / "skills_runtime" / "y.md").write_text("EVIL-CWD-MARKER")
    text = skills_loader.load_skills(refresh=True)
    assert text and "EVIL" not in text
    assert "EVIL" not in prompts.full_system_prompt()
    skills_loader.load_skills(refresh=True)


def test_c7_loader_only_opens_files_inside_skills_runtime(monkeypatch):
    opened = []
    real_read = Path.read_text
    real_open = Path.open

    def spy_read(self, *a, **k):
        opened.append(Path(self).resolve())
        return real_read(self, *a, **k)

    def spy_open(self, *a, **k):
        opened.append(Path(self).resolve())
        return real_open(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", spy_read)
    monkeypatch.setattr(Path, "open", spy_open)
    import builtins
    real_builtin = builtins.open
    monkeypatch.setattr(builtins, "open",
                        lambda f, *a, **k: (opened.append(Path(str(f)).resolve()), real_builtin(f, *a, **k))[1])
    skills_loader.load_skills(refresh=True)
    allowed = (ROOT / "job_advisor" / "skills_runtime").resolve()
    assert opened and all(p.parent == allowed for p in opened), opened
    assert not any(".agents" in str(p) for p in opened)


def test_c7_deterministic_across_processes_and_cwd(tmp_path):
    code = ("import sys, hashlib; sys.path.insert(0, sys.argv[1]);"
            "from job_advisor import skills_loader as s, prompts as p;"
            "print(hashlib.sha256(s.load_skills().encode()).hexdigest(),"
            "hashlib.sha256(p.full_system_prompt().encode()).hexdigest())")
    outs = set()
    for seed, cwd in (("0", tmp_path), ("123", ROOT), ("random", ROOT / "tests")):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        r = subprocess.run([sys.executable, "-c", code, str(ROOT)], cwd=cwd, env=env,
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout.strip())
    assert len(outs) == 1
    here = hashlib.sha256(skills_loader.load_skills(refresh=True).encode()).hexdigest()
    assert here in outs.pop()


def test_c7_frozen_path_stays_in_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert skills_loader.skills_dir() == tmp_path / "job_advisor" / "skills_runtime"
    assert skills_loader.load_skills(refresh=True) == ""  # missing dir -> empty, no fallback elsewhere
    monkeypatch.delattr(sys, "_MEIPASS")
    assert skills_loader.load_skills(refresh=True)


def test_c7_spec_bundles_skills_runtime_only():
    spec = (ROOT / "herbert.spec").read_text(encoding="utf-8")
    assert "skills_runtime" in spec and ".agents" not in spec


def test_c7_skills_no_frontmatter_no_claude_refs():
    for f in (ROOT / "job_advisor" / "skills_runtime").glob("*.md"):
        t = f.read_text(encoding="utf-8")
        assert ".agents" not in t and "~/" not in t
    t = skills_loader.load_skills(refresh=True)
    assert not t.startswith("---") and "allowed-tools" not in t


# ================================================================== 8. exposure / UI cross-check

EXPECTED_24 = {
    "get_state", "new_session", "close_session", "get_messages", "list_models", "set_model",
    "set_api_key", "set_anonymisation_model", "pick_cv", "set_advert", "send", "cancel",
    "validate", "acknowledge", "export", "get_usage", "set_budget", "kb_status", "kb_add_files",
    "kb_reindex", "kb_clear", "window_minimize", "window_toggle_maximize", "window_close",
}


def test_c8_exactly_24_functions_exposed():
    assert set(PUBLIC_METHODS) == EXPECTED_24 and len(PUBLIC_METHODS) == 24
    fns = make_api_functions(Backend())
    assert sorted(f.__name__ for f in fns) == sorted(EXPECTED_24)
    assert all(not f.__name__.startswith("_") for f in fns)
    public = {n for n in dir(Backend) if not n.startswith("_") and callable(getattr(Backend, n))}
    assert public == EXPECTED_24  # nothing public that is not exposed, nothing exposed that is missing


def test_c8_bridge_never_raises_on_hostile_args(tmp_path, monkeypatch):
    b, sid, s, client = make_backend(tmp_path, monkeypatch)
    hostile = [None, 0, -1, 1e999, "", "x" * 100, {"a": 1}, [1, "a", None], True, object.__name__, 10 ** 400]
    for fn in make_api_functions(b):
        if fn.__name__ in ("window_close",):
            continue
        for a in hostile:
            for args in ((), (a,), (a, a), (sid, a), (sid, a, a)):
                r = fn(*args)
                assert isinstance(r, dict) and isinstance(r.get("ok"), bool), (fn.__name__, args)
                json.dumps(r)
                if not r["ok"]:
                    assert r["error"]["code"] in providers.ERROR_CODES, (fn.__name__, args, r)
    # the session survived and is not stuck busy
    assert not (s.generating or s.validating or s.exporting)


def test_c8_js_names_resolve_by_exact_lookup_only():
    fns = {f.__name__: f for f in make_api_functions(Backend())}
    for evil in ("_keys", "__class__", "_window", "get_state.__globals__", "kb._root", "_kb"):
        assert evil not in fns
    for f in fns.values():
        assert not hasattr(f, "__self__")


APP_JS = (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
I18N_JS = (ROOT / "ui" / "i18n.js").read_text(encoding="utf-8")
MOCK_JS = (ROOT / "ui" / "mock.js").read_text(encoding="utf-8")
INDEX_HTML = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")


def _ui_api_calls(js):
    names = set(re.findall(r"""\b(?:api|apiQuiet|act|callApi)\(\s*['"]([a-z_]+)['"]""", js))
    names |= set(re.findall(r"""pywebview\.api\.([a-zA-Z_]+)""", js))
    names |= set(re.findall(r"""pywebview\.api\[\s*['"]([a-z_]+)['"]""", js))
    return names


def test_c8_ui_calls_only_existing_backend_functions():
    calls = _ui_api_calls(APP_JS)
    assert len(calls) >= 20
    assert calls <= EXPECTED_24, calls - EXPECTED_24
    # no other bridge access pattern (dynamic names must come from the checked helpers)
    assert not re.search(r"pywebview\.api\[(?!method\])", APP_JS)
    assert re.findall(r"window\.pywebview\.api\[(\w+)\]", APP_JS) == ["method"]
    # every `method` passed through act(...) is one of the above
    assert {"kb_add_files", "kb_reindex", "kb_clear", "get_usage", "set_budget", "kb_status"} <= calls
    # the UI uses every exposed function
    assert EXPECTED_24 - calls == set(), EXPECTED_24 - calls


def test_c8_ui_argument_counts_match_backend_signatures():
    import inspect
    for m in re.finditer(r"""\b(api|apiQuiet)\(\s*['"]([a-z_]+)['"]((?:[^()]|\([^()]*\))*)\)""", APP_JS):
        name, rest = m.group(2), m.group(3)
        sig = inspect.signature(getattr(Backend, name))
        params = [p for p in sig.parameters.values() if p.name != "self"]
        n = 0 if not rest.strip() else len([x for x in re.split(r",(?![^()\[\]{}]*[)\]}])", rest.strip().lstrip(",")) if x.strip()])
        assert n == len(params), (name, n, [p.name for p in params])


def _codes_in_backend():
    codes = set(providers.ERROR_CODES)
    for path in list((ROOT / "job_advisor").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = getattr(node.func, "id", getattr(node.func, "attr", ""))
                if fn in ("_err", "ProviderError", "KbError", "_emit_error", "StaleSession") and node.args:
                    a = node.args[-1] if fn == "_emit_error" else node.args[0]
                    if fn == "_emit_error":
                        a = node.args[1]
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        codes.add(a.value)
                if fn == "Validation" and len(node.args) >= 4 and isinstance(node.args[3], ast.Constant) \
                        and isinstance(node.args[3].value, str):
                    codes.add(node.args[3].value)
                for kw in node.keywords:
                    if kw.arg == "error" and isinstance(kw.value, ast.Tuple) and isinstance(kw.value.elts[0], ast.Constant):
                        codes.add(kw.value.elts[0].value)
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "code" for t in node.targets) \
                    and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                codes.add(node.value.value)
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple) and len(node.value.elts) == 2 \
                    and all(isinstance(e, ast.Constant) or isinstance(e, ast.JoinedStr) for e in node.value.elts) \
                    and path.name == "providers.py" and isinstance(node.value.elts[0], ast.Constant):
                codes.add(node.value.elts[0].value)
    return codes


def _dict_keys(block):
    return set(re.findall(r"""'([\w.]+)'\s*:""", block))


def _i18n_blocks():
    es_start, en_start = I18N_JS.index("    es: {"), I18N_JS.index("    en: {")
    return I18N_JS[es_start:en_start], I18N_JS[en_start:I18N_JS.index("let lang")]


def test_c8_every_backend_error_code_has_es_and_en_strings():
    es, en = _i18n_blocks()
    es_k, en_k = _dict_keys(es), _dict_keys(en)
    codes = _codes_in_backend()
    assert {"budget_exceeded", "pii_leak_blocked", "invalid_budget", "kb_unsupported_file",
            "kb_too_large", "kb_failed", "embed_model_unavailable", "refusal",
            "local_model_unavailable", "export_invalid_json"} <= codes
    for c in codes:
        assert f"err.{c}" in es_k, f"ES missing err.{c}"
        assert f"err.{c}" in en_k, f"EN missing err.{c}"
    assert "err.unknown" in es_k and "err.unknown" in en_k


def test_c8_i18n_es_en_parity_and_translated():
    es, en = _i18n_blocks()
    assert _dict_keys(es) == _dict_keys(en), (_dict_keys(es) ^ _dict_keys(en))
    pairs_es = dict(re.findall(r"""'([\w.]+)':\s*'((?:[^'\\]|\\.)*)'""", es))
    pairs_en = dict(re.findall(r"""'([\w.]+)':\s*'((?:[^'\\]|\\.)*)'""", en))
    for k, v in pairs_es.items():
        assert set(re.findall(r"\{(\w+)\}", v)) == set(re.findall(r"\{(\w+)\}", pairs_en[k])), k
    for code in ("budget_exceeded", "pii_leak_blocked", "invalid_budget", "kb_unsupported_file",
                 "kb_too_large", "kb_failed", "embed_model_unavailable", "refusal"):
        assert pairs_es[f"err.{code}"] != pairs_en[f"err.{code}"], f"err.{code} not translated to ES"
    for k in pairs_es:
        if k.startswith(("kb.", "usage.")) and len(pairs_en[k]) > 14:
            assert pairs_es[k] != pairs_en[k], f"{k} not translated"


def test_c8_ui_i18n_keys_exist():
    es, en = _i18n_blocks()
    keys = _dict_keys(es)
    used = set(re.findall(r"""\bt\(\s*['"]([\w.]+)['"]""", APP_JS))
    used |= set(re.findall(r"""data-i18n(?:-aria|-title|-ph|-placeholder)?="([\w.]+)\"""", INDEX_HTML))
    assert used
    dynamic = {k for k in used if k.endswith(".")}  # t('validation.kind.' + kind)
    for prefix, suffixes in (("validation.kind.", ("claim", "placeholder")),
                             ("validation.source.", ("programmatic", "llm", "restore"))):
        assert prefix in dynamic
        assert all(prefix + x in keys for x in suffixes), prefix
    missing = {k for k in used - dynamic if k not in keys}
    assert not missing, missing


def test_c8_ui_handles_every_backend_event_type():
    emitted = set(re.findall(r'"type":\s*"(\w+)"', (ROOT / "job_advisor" / "api.py").read_text(encoding="utf-8")))
    handled = set(re.findall(r"""case '(\w+)':""", APP_JS[APP_JS.index("function onEvent"):]))
    assert {"session", "message", "error", "validation", "export", "window", "usage", "kb"} <= emitted
    assert emitted <= handled, emitted - handled


def test_c8_ui_does_not_render_untrusted_html_for_new_fields():
    # KB path / last_error / provider labels must not go through innerHTML
    for m in re.finditer(r"innerHTML\s*=", APP_JS):
        line = APP_JS[APP_JS.rfind("\n", 0, m.start()) + 1: APP_JS.find("\n", m.start())]
        assert "kb" not in line.lower() and "usage" not in line.lower(), line


# ================================================================== 9. v2.1 regressions on the Anthropic path

def test_c9_n01_raw_history_and_epoch_on_anthropic(anth_s):
    s, client = anth_s
    client.reply = lambda kw: _name_ph(s) + " is the draft"
    r = providers.generate_reply_full(s, "anthropic", "claude-sonnet-5-5", "k")
    s.messages.append(Message(role="assistant", content=r.text, raw=r.raw, raw_epoch=r.raw_epoch))
    s.messages.append(Message(role="user", content="shorter please"))
    providers.generate_reply(s, "anthropic", "claude-sonnet-5-5", "k")
    sent2 = client.kw["messages"][-2]["content"]
    assert sent2 == r.raw and "Juan Perez" not in sent2  # raw placeholder text is re-sent
    # stale epoch: restored content is re-anonymised and the leak gate still passes
    s.invalidate_key()
    providers.generate_reply(s, "anthropic", "claude-sonnet-5-5", "k")
    assert "Juan Perez" not in client.sent_text().split("\n\n")[-1]
    for v in PII:
        assert v.lower() not in client.sent_text().lower()


def test_c9_n03_validator_fail_closed_anthropic(be):
    b, sid, s, client = be
    b.send(sid, "letter")
    for bad in ("not json", '{"verdicts": []}', '{"verdicts":[{"i":1,"backed":true,"reason":"r"}]}',
                '{"verdicts":[{"i":1,"backed":"yes"},{"i":2,"backed":true}]}',
                '{"verdicts":[{"i":1,"backed":true},{"i":1,"backed":true}]}', "", "[]"):
        client.reply = bad
        b.validate(sid)
        v = b._window.of("validation")[-1]["validation"]
        assert v["status"] == "failed" and v["detail"] == "validation_failed", bad
        assert not s.can_export()
    client.reply = lambda kw: "x"
    client.stop_reason = "refusal"
    b.validate(sid)
    assert b._window.of("validation")[-1]["validation"]["detail"] == "refusal"
    client.stop_reason = "end_turn"
    client.reply = verdicts_reply_anthropic({1})
    b.validate(sid)
    v = b._window.of("validation")[-1]["validation"]
    assert v["status"] == "unbacked" and not s.can_export()


def test_c9_n02_chunked_name_detection_fail_closed(monkeypatch):
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", lambda t, m, progress=None: [])
    with pytest.raises(Exception):
        anonymisation.build_key("lorem ipsum dolor " * 400, "qwen")


def test_c9_n04_redos_pathological_inputs():
    cases = ["a" * 200_000, "a." * 100_000, "a@" * 50_000, "@" * 100_000,
             "a" * 100_000 + "@" + "b" * 100_000, ("x" * 60 + ".") * 5000 + "@", "a" * 70 + "@" + "b." * 50_000]
    for t in cases:
        t0 = time.perf_counter()
        anonymisation.anonymise_text(t, {})
        assert time.perf_counter() - t0 < 3.0, t[:20]
    local = "x" * 200
    assert local not in anonymisation.anonymise_text(f"{local}@example.com", {})


def test_c9_n05_n07_extraction_isolated(tmp_path):
    """Corrupt documents are handled by the KB and ingestion without raising."""
    with pytest.raises(ingestion.IngestionError):
        ingestion.extract_text("a.pdf", b"%PDF-garbage")
    with pytest.raises(ingestion.IngestionError):
        ingestion.extract_text("a.docx", b"PK\x03\x04junk")
    with pytest.raises(ingestion.IngestionError):
        ingestion.extract_text("a.exe", b"MZ")


def test_c9_address_and_postcode_on_anthropic_path(anth_s):
    s, client = anth_s
    s.cv_text = "Juan Perez\nAv. de América 5, 28028 Madrid\nSalary 28000 euros, 41000 users"
    s.messages[-1].content = "Vivo en Calle Mayor 12, 3º B, 28013 Madrid"
    providers.generate_reply(s, "anthropic", "claude-sonnet-5-5", "k")
    sent = client.sent_text()
    for v in ("América", "28028", "Calle Mayor", "28013"):
        assert v not in sent, v
    assert "28000" in sent and "41000" in sent  # ordinary numbers survive


def test_c9_cloud_gate_covers_openai_dialect_unchanged(fake_client, session):
    providers.generate_reply(session, "groq", "m", "k")
    for v in PII:
        assert v.lower() not in fake_client.sent_text().lower()
    assert "temperature" in fake_client.calls[0]  # non-Anthropic unchanged


# ================================================================== 10. ui/mock.js vs backend contract

def _mock_methods():
    block = MOCK_JS[MOCK_JS.index("const apiMock = {"):MOCK_JS.index("window.pywebview = {")]
    return set(re.findall(r"^\s{6}(?:async\s+)?([a-z_]+)\(", block, re.M))


def test_c10_mock_implements_exactly_the_exposed_functions():
    assert _mock_methods() == EXPECTED_24


def test_c10_mock_arity_matches_backend():
    import inspect
    block = MOCK_JS[MOCK_JS.index("const apiMock = {"):]
    for name in EXPECTED_24:
        m = re.search(rf"async {name}\(([^)]*)\)", block)
        assert m, name
        mock_n = len([x for x in m.group(1).split(",") if x.strip()])
        real_n = len([p for p in inspect.signature(getattr(Backend, name)).parameters if p != "self"])
        assert mock_n == real_n, (name, mock_n, real_n)


def test_c10_mock_shapes_match_backend_types():
    # Usage / KbStatus keys
    usage_keys = set(re.findall(r"(?:^|[{,])\s*(\w+):", re.search(r"const newUsage = \(\) => \(\{(.*?)\}\)", MOCK_JS).group(1)))
    assert usage_keys == set(Session().to_info()["usage"])
    kb_blk = re.search(r"const kb = \{(.*?)\};", MOCK_JS).group(1)
    kb_keys = set(re.findall(r"(?:^|[{,])\s*(\w+):", kb_blk))
    assert kb_keys == {"path", "docs", "chunks", "indexing", "embed_model", "embed_available", "last_error"}
    # SessionInfo keys in mock vs backend
    mk = re.search(r"sessions\[id\] = \{(.*?)\};", MOCK_JS).group(1)
    mock_session = set(re.findall(r"(?:^|[{,])\s*(\w+):", mk))
    if re.match(r"\s*id,", mk):  # shorthand property `{ id, title: ...}`
        mock_session.add("id")
    assert mock_session == set(Session().to_info())
    # providers
    assert set(re.findall(r"id: '(\w+)'", MOCK_JS[MOCK_JS.index("const providers"):MOCK_JS.index("let anon")])) == set(providers.PROVIDERS)
    # Anthropic fixed model list, default first
    assert "['claude-sonnet-5-5', 'claude-haiku-5-5', 'claude-opus-5-5']" in MOCK_JS
    # mock error codes are real codes
    for code in re.findall(r"err\('(\w+)'\)", MOCK_JS) + re.findall(r"code: '(\w+)'", MOCK_JS):
        assert code in providers.ERROR_CODES, code
    # event types the mock emits are handled by the UI
    for t in re.findall(r"type: '(\w+)'", MOCK_JS):
        assert f"case '{t}'" in APP_JS, t
    # budget range identical
    assert "usd > 0 && usd <= 100" in MOCK_JS and usage.MAX_BUDGET_USD == 100.0


def test_c10_mock_get_state_has_all_backend_keys():
    start = MOCK_JS.index("async get_state()")
    body = MOCK_JS[start:MOCK_JS.index("async new_session")]
    backend_keys = set(Backend().get_state()) - {"ok"}
    mock_keys = set(re.findall(r"(\w+):", body[body.index("return ok({"):]))
    assert backend_keys <= mock_keys, backend_keys - mock_keys


# ================================================================== extra hardening / SDK conformity

def test_c4_request_kwargs_are_accepted_by_the_real_sdk_signature(anth_s):
    """The exact kwargs we send must bind to the installed SDK's create() (no network)."""
    import inspect
    s, client = anth_s
    providers.generate_reply(s, "anthropic", "claude-sonnet-5-5", "k")
    providers.generate_reply(s, "anthropic", "claude-haiku-5-5", "k")
    real = anthropic.Anthropic(api_key="sk-unused")
    for endpoint, kw in client.calls:
        fn = real.beta.messages.create if endpoint == "beta" else real.messages.create
        inspect.signature(fn).bind(**kw)


def test_c2_env_key_is_never_used_without_settings_key(be, monkeypatch):
    b, sid, s, client = be
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
    b.set_api_key("anthropic", "")
    assert b.send(sid, "hi")["error"]["code"] == "no_api_key" and client.calls == []
    assert b.list_models("anthropic")["error"]["code"] == "no_api_key"


def test_c2_base_url_not_overridable_by_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://evil.example")
    c = providers.build_client("anthropic", "sk-x")
    assert "evil.example" not in str(c.base_url)


def test_c6_files_added_during_indexing_get_indexed(tmp_path, monkeypatch):
    base = KnowledgeBase(tmp_path / "kbq", spawn=lambda fn: fn())
    late = tmp_path / "late.md"
    late.write_text(DOCS["ats.md"], encoding="utf-8")

    class Client(FakeEmbedClient):
        done = False

        def _create(self, model, input):
            if not Client.done:
                Client.done = True
                base.add_files([str(late)])  # user adds another document mid-run ...
                base.reindex_async()          # ... and the second request is dropped (returns False)
            return super()._create(model, input)

    monkeypatch.setattr(embeddings, "make_client", lambda timeout=60.0: Client())
    _add(base, tmp_path, {"first.md": DOCS["salary.md"]})
    base.index_now()
    assert base.status()["docs"] == 2 and any("ATS" in c.title for c in base._retriever.chunks)
