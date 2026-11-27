import json
from types import SimpleNamespace

import pytest

from job_advisor import anonymisation, docgen, providers
from job_advisor.api import Backend as Api
from job_advisor.session import Message, SessionManager, Validation
from conftest import CV, FakeClient

_PREFIX = "window.herbert && window.herbert.onEvent("


def test_sessions_isolated_and_close():
    m = SessionManager()
    a, b = m.create(), m.create()
    a.cv_text, a.advert_text = "cv-a", "ad-a"
    a.messages.append(Message("user", "hi a"))
    a.redaction_key = {"[[PII:NAME:0001]]": "A"}
    assert b.cv_text == "" and b.advert_text == "" and b.messages == [] and b.redaction_key is None
    assert m.close(a.id) and m.get(a.id) is None
    assert a.cv_text == "" and a.messages == [] and a.redaction_key is None
    assert not m.close(a.id)
    assert m.get(b.id) is b


def test_parse_cv_and_cover_letter(tmp_path):
    cv = docgen.parse_document(json.dumps({
        "kind": "cv", "name": "N",
        "sections": [
            {"title": "Experience", "items": [{"role": "Dev", "company": "X", "period": "2018-2022",
                                              "achievements": ["Did <b>things</b> & more " * 20]}]},
            {"title": "Summary", "paragraphs": ["Hello"]}]}))
    cl = docgen.parse_document('{"kind":"cover_letter","paragraphs":["Dear sir", "Bye"]}')
    assert isinstance(cv, docgen.CvDocument) and isinstance(cl, docgen.CoverLetterDocument)
    with pytest.raises(ValueError):
        docgen.parse_document('{"kind":"other"}')
    with pytest.raises(ValueError):
        docgen.parse_document("nope")
    for doc, n in ((cv, "cv"), (cl, "cl")):
        docgen.write_docx(doc, str(tmp_path / f"{n}.docx"))
        docgen.write_pdf(doc, str(tmp_path / f"{n}.pdf"))
        assert (tmp_path / f"{n}.docx").stat().st_size > 0
        assert (tmp_path / f"{n}.pdf").read_bytes().startswith(b"%PDF")


def test_restore_document_per_field():
    doc = docgen.parse_document('{"kind":"cover_letter","paragraphs":["Hi [[PII:NAME:0001]] [[PII:NAME:0007]]"]}')
    out, un = docgen.restore_document(doc, {"[[PII:NAME:0001]]": 'Jo "Q" \\ Smith'})
    assert out.paragraphs[0].startswith('Hi Jo "Q" \\ Smith') and un == ["[[PII:NAME:0007]]"]


class Win:
    def __init__(self):
        self.events = []
        self.dialog = None

    def evaluate_js(self, js):
        assert js.startswith(_PREFIX)
        self.events.append(json.loads(js[len(_PREFIX):-1]))

    def create_file_dialog(self, *a, **k):
        return self.dialog


@pytest.fixture
def api():
    a = Api()
    a._window = Win()
    a._spawn = lambda fn, *args: fn(*args)  # run workers synchronously
    return a


def test_api_errors_not_exceptions(api):
    calls = (lambda: api.get_messages("nope"), lambda: api.send("nope", "x"),
             lambda: api.close_session("nope"), lambda: api.cancel("nope"),
             lambda: api.validate("nope"), lambda: api.export("nope", "docx"),
             lambda: api.acknowledge("nope", []), lambda: api.set_advert("nope", "x"),
             lambda: api.pick_cv("nope"), lambda: api.set_model("nope", "local", "m"))
    for call in calls:
        r = call()
        assert r["ok"] is False and r["error"]["code"] == "unknown_session"
    assert api.send(None, None)["ok"] is False


def test_api_send_preconditions_and_flow(api, monkeypatch):
    sid = api.new_session()["session"]["id"]
    assert api.send(sid, "hi")["error"]["code"] == "no_cv"
    api._manager.get(sid).cv_text = CV
    assert api.send(sid, "hi")["error"]["code"] == "no_model"
    api.set_model(sid, "groq", "m")
    assert api.send(sid, "hi")["error"]["code"] == "no_api_key"
    assert api.send(sid, "x" * 20001)["error"]["code"] == "message_too_long"
    assert api.set_advert(sid, "x" * 50001)["error"]["code"] == "advert_too_long"
    assert api.set_api_key("groq", "sk-secret")["ok"]
    import re
    client = FakeClient(reply=lambda kw: "Hello " + re.findall(
        r"\[\[PII:NAME:\d+\]\]", json.dumps(kw["messages"][1:]))[0])
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", lambda t, m, progress=None: ["Juan Perez"])
    monkeypatch.setattr(anonymisation, "default_anonymisation_model", lambda: "qwen")
    r = api.send(sid, "I am Juan Perez")
    assert r["ok"] and r["message"]["role"] == "user"
    assert "Juan Perez" not in client.sent_text()
    types = [e["type"] for e in api._window.events]
    assert "message" in types and types.count("session") >= 2
    msgs = api.get_messages(sid)["messages"]
    assert msgs[-1]["role"] == "assistant" and "Juan Perez" in msgs[-1]["content"]
    assert "sk-secret" not in json.dumps(api.get_state())


def test_api_cancel_discards_result(api, monkeypatch):
    sid = api.new_session()["session"]["id"]
    s = api._manager.get(sid)
    s.cv_text = CV
    api.set_model(sid, "local", "m")
    client = FakeClient()

    def create(**kw):
        api.cancel(sid)  # cancel while the call is in flight
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="late"))])

    client.chat.completions.create = create
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    assert api.send(sid, "hi")["ok"]
    assert [m for m in s.messages if m.role == "assistant"] == []
    assert not s.generating


def test_api_local_model_down_error_code(api, monkeypatch):
    sid = api.new_session()["session"]["id"]
    api._manager.get(sid).cv_text = CV
    api.set_model(sid, "groq", "m")
    api.set_api_key("groq", "k")

    def down():
        raise anonymisation.LocalModelUnavailable("x")

    monkeypatch.setattr(anonymisation, "list_local_models", down)
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: FakeClient())
    api.send(sid, "hi")
    errs = [e for e in api._window.events if e["type"] == "error"]
    assert errs and errs[0]["error"]["code"] == "local_model_unavailable"


def test_api_export_blocked_and_pick_cv(api, tmp_path):
    sid = api.new_session()["session"]["id"]
    assert api.export(sid, "docx")["error"]["code"] == "export_blocked"
    api._window.dialog = None
    assert api.pick_cv(sid) == {"ok": True, "cancelled": True}
    (tmp_path / "x.txt").write_text("a")
    api._window.dialog = (str(tmp_path / "x.txt"),)
    assert api.pick_cv(sid)["error"]["code"] == "unsupported_file"
    from docx import Document
    d = Document()
    d.add_paragraph("Hello CV")
    p = tmp_path / "My CV.docx"
    d.save(str(p))
    api._window.dialog = (str(p),)
    r = api.pick_cv(sid)
    assert r["ok"] and r["warning"] == "scanned_pdf" and r["session"]["title"] == "My CV"


def test_api_full_export(api, monkeypatch, tmp_path):
    sid = api.new_session()["session"]["id"]
    s = api._manager.get(sid)
    s.cv_text = CV
    api.set_model(sid, "local", "m")
    d = Message("assistant", "Letter draft")
    s.messages.append(d)
    s.validation = Validation(d.id, "ok", [])
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: FakeClient(
        reply='{"kind":"cover_letter","paragraphs":["Hi"]}'))
    api._window.dialog = str(tmp_path / "out")
    assert api.export(sid, "docx")["ok"]
    ev = [e for e in api._window.events if e["type"] == "export"][-1]
    assert ev["ok"] and ev["path"].endswith(".docx") and (tmp_path / "out.docx").exists()
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: FakeClient(reply="nope"))
    api.export(sid, "pdf")
    ev = [e for e in api._window.events if e["type"] == "export"][-1]
    assert not ev["ok"] and ev["error"]["code"] == "export_invalid_json"
