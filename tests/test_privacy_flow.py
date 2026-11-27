import json

import httpx2 as httpx
import openai
import pytest

from job_advisor import anonymisation, docgen, prompts, providers, validation
from job_advisor.session import Message, Validation, ValidationItem
from conftest import PII, FakeClient, ph, verdicts_reply


def _no_pii(text):
    low = text.lower()
    for v in PII:
        assert v.lower() not in low, v


def test_outbound_cloud_has_no_pii(fake_client, session):
    msgs = [{"role": "system", "content": prompts.full_system_prompt()},
            {"role": "user", "content": "CV:\n" + session.cv_text},
            {"role": "user", "content": "I am Juan Perez, mail juan.perez@example.com, phone 612345678"},
            {"role": "assistant", "content": "Hello JUAN PEREZ from acme corp"}]
    out = providers.outbound_messages(session, "groq", msgs)
    _no_pii("\n".join(m["content"] for m in out))
    assert "[[PII:" in out[1]["content"]


def test_outbound_new_pii_extends_same_key(fake_client, session):
    out = providers.outbound_messages(session, "groq", [{"role": "user", "content": "mail new@x.org"}])
    assert "new@x.org" not in out[0]["content"]
    assert "new@x.org" in session.redaction_key.values()


def test_outbound_local_is_original(session):
    msgs = [{"role": "user", "content": session.cv_text}]
    assert providers.outbound_messages(session, "local", msgs)[0]["content"] == session.cv_text


def test_key_cached_and_invalidated(monkeypatch, session):
    calls = []
    monkeypatch.setattr(anonymisation, "_local_model_named_entities",
                        lambda t, m, progress=None: calls.append(1) or ["Juan Perez"])
    k1 = providers.ensure_redaction_key(session)
    k2 = providers.ensure_redaction_key(session)
    assert k1 is k2 and len(calls) == 1
    session.invalidate_key()
    providers.ensure_redaction_key(session)
    assert len(calls) == 2


def test_chat_cloud_payload_and_restore(fake_client, session):
    fake_client.reply = f"Dear {ph(session, 'Juan Perez')}, contact [[PII:NAME:0099]]"
    text, unmatched = providers.generate_reply(session, "groq", "m", "k")
    _no_pii(fake_client.sent_text())
    assert "extra_body" not in fake_client.calls[0]
    assert text.startswith("Dear Juan Perez")
    assert unmatched == ["[[PII:NAME:0099]]"]


def test_chat_local_sends_original(fake_client, session):
    session.provider = "local"
    providers.generate_reply(session, "local", "m", "")
    assert "Juan Perez" in fake_client.sent_text()


def test_validator_cloud_no_pii(fake_client, session):
    fake_client.reply = verdicts_reply()
    draft = Message(role="assistant", content="Juan Perez built payment systems at Acme Corp.")
    session.messages.append(draft)
    v = validation.validate_draft(session, draft, "groq", "m", "k")
    _no_pii(fake_client.sent_text())
    assert v.status in ("ok", "unbacked") and v.detail is None


def test_validator_fail_closed_on_exception(session, monkeypatch):
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: FakeClient(exc=RuntimeError("boom")))
    draft = Message(role="assistant", content="Built payment systems.")
    session.messages.append(draft)
    v = validation.validate_draft(session, draft, "local", "m", "")
    assert v.status == "failed"
    session.validation = v
    assert session.can_export() is False


def test_validator_fail_closed_on_garbage(fake_client, session):
    fake_client.reply = "everything looks fine!"
    draft = Message(role="assistant", content="Built payment systems.")
    session.messages.append(draft)
    v = validation.validate_draft(session, draft, "groq", "m", "k")
    assert v.status == "failed" and v.detail == "validation_failed"


def test_validator_fails_closed_if_local_model_down(monkeypatch, session):
    def boom(t, m):
        raise anonymisation.LocalModelUnavailable("x")

    monkeypatch.setattr(anonymisation, "_local_model_named_entities", boom)
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: FakeClient(reply="[]"))
    draft = Message(role="assistant", content="Built payment systems.")
    v = validation.validate_draft(session, draft, "groq", "m", "k")
    assert v.status == "failed" and v.detail == "local_model_unavailable"


def test_validator_flags_unrestored_placeholders(fake_client, session):
    fake_client.reply = verdicts_reply()
    draft = Message(role="assistant", content="Hi [[PII:NAME:0042]]", unmatched=["[[PII:NAME:0042]]"])
    v = validation.validate_draft(session, draft, "groq", "m", "k")
    ph = [i for i in v.items if i.kind == "placeholder"]
    assert len(ph) == 1 and ph[0].source == "restore" and v.status == "unbacked"


def test_validator_restores_llm_claims(fake_client, session):
    fake_client.reply = verdicts_reply(unbacked=(1,))
    draft = Message(role="assistant", content="Led a team at Acme Corp of fifty people today.")
    v = validation.validate_draft(session, draft, "groq", "m", "k")
    texts = [i.text for i in v.items if i.source == "llm"]
    assert texts and all("[[PII" not in t for t in texts)


def test_export_conversion_no_pii_and_json_mode(fake_client, session):
    fake_client.reply = json.dumps({"kind": "cover_letter", "paragraphs": ["Hi " + ph(session, "Juan Perez")]})
    comp = providers.convert_draft_to_json(
        session, "google", "m", "k", "Dear Acme Corp, I am Juan Perez, 612345678.")
    _no_pii(fake_client.sent_text())
    assert fake_client.calls[0]["response_format"] == {"type": "json_object"}
    doc = docgen.parse_document(comp.text)
    doc, un = docgen.restore_document(doc, dict(session.redaction_key))
    assert un == [] and "Juan Perez" in doc.paragraphs[0]


def test_export_no_json_mode_for_groq(fake_client, session):
    fake_client.reply = "{}"
    providers.convert_draft_to_json(session, "groq", "m", "k", "x")
    assert "response_format" not in fake_client.calls[0]


def test_can_export_rules(session):
    d = Message(role="assistant", content="draft")
    session.messages.append(d)
    assert not session.can_export()
    session.validation = Validation(d.id, "ok", [])
    assert session.can_export()
    item = ValidationItem("i1", "claim", "x", "llm")
    session.validation = Validation(d.id, "unbacked", [item])
    assert not session.can_export()
    item.acknowledged = True
    assert session.can_export()
    session.validation = Validation("other", "ok", [])
    assert not session.can_export()
    session.validation = Validation(d.id, "failed", [])
    assert not session.can_export()


@pytest.mark.parametrize("make,code", [
    ("rate", "rate_limit"), ("s404", "model_unavailable"), ("s401", "no_api_key"),
    ("conn", "connection"), ("timeout", "connection"),
])
def test_error_mapping(make, code):
    req = httpx.Request("POST", "http://x")

    def resp(c):
        return httpx.Response(c, request=req)

    exc = {
        "rate": openai.RateLimitError("x", response=resp(429), body=None),
        "s404": openai.NotFoundError("x", response=resp(404), body=None),
        "s401": openai.AuthenticationError("x", response=resp(401), body=None),
        "conn": openai.APIConnectionError(request=req),
        "timeout": openai.APITimeoutError(request=req),
    }[make]
    assert providers.classify_exception(exc)[0] == code
