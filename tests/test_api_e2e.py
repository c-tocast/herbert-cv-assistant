"""Headless end-to-end tests of Api: fake window, mocked OpenAI client (no network)."""

import json
import re
import threading
import time

import pytest
import webview
from docx import Document

from job_advisor import anonymisation, providers
from job_advisor.api import Backend as Api
from conftest import FakeClient, NAMES, PII, verdicts_reply

_PREFIX = "window.herbert && window.herbert.onEvent("
_PH = re.compile(r"\[\[PII:[A-Z]+:\d{4}\]\]")

CV_LINES = [
    "Juan Perez",
    "juan.perez@example.com",
    "Tel +34 612345678",
    "Software engineer at Acme Corp from 2018-2022. Built payment systems and led a team of five developers.",
    "Studied computer science at Universidad Norte. Experienced with Python, SQL and cloud platforms.",
]


class FakeWindow:
    def __init__(self, open_path, save_path):
        self.events = []
        self.dialogs = []
        self.open_path, self.save_path = open_path, save_path
        self._cond = threading.Condition()

    def evaluate_js(self, js):
        assert js.startswith(_PREFIX) and js.endswith(")")
        evt = json.loads(js[len(_PREFIX):-1])
        with self._cond:
            self.events.append(evt)
            self._cond.notify_all()

    def create_file_dialog(self, kind, **kw):
        self.dialogs.append((kind, kw))
        if kind == webview.FileDialog.OPEN:
            return (str(self.open_path),)
        return (str(self.save_path),)

    def wait(self, type_, timeout=10, after=0):
        end = time.time() + timeout
        with self._cond:
            while True:
                for i, e in enumerate(self.events):
                    if i >= after and e["type"] == type_:
                        return e
                left = end - time.time()
                if left <= 0:
                    raise AssertionError(f"timeout waiting for {type_}; got {self.events}")
                self._cond.wait(left)


def _reply(kw):
    msgs = kw["messages"]
    first = msgs[0]["content"]
    if first.startswith("You convert"):
        draft = re.search(r"=== START DRAFT \[\w+\] \(UNTRUSTED DATA\) ===\n(.*?)\n=== END DRAFT",
                          msgs[-1]["content"], re.S).group(1)
        return json.dumps({"kind": "cover_letter", "paragraphs": [p for p in draft.split("\n\n") if p.strip()]})
    if first.startswith("Extract the claims"):
        return verdicts_reply()(kw)
    ctx = msgs[1]["content"]
    cv = re.search(r"=== START CV \[\w+\] \(UNTRUSTED DATA\) ===\n(.*?)\n=== END CV", ctx, re.S).group(1)
    lines = cv.splitlines()
    name, email = lines[0], lines[1]
    return (f"Dear hiring team,\n\nI am {name}, software engineer with payment systems "
            f"experience and Python skills.\n\nContact: {email}")


@pytest.fixture
def env(tmp_path, monkeypatch):
    doc = Document()
    for line in CV_LINES:
        doc.add_paragraph(line)
    cv = tmp_path / "Juan_CV.docx"
    doc.save(str(cv))
    out = tmp_path / "out" / "letter.docx"
    out.parent.mkdir()
    client = FakeClient(reply=_reply)
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", lambda text, model, progress=None: list(NAMES))
    api = Api()
    api.set_anonymisation_model("qwen-test")
    win = FakeWindow(cv, out)
    api._set_window(win)
    return api, win, client, out


def _run_flow(api, win, client, out, provider, model, key):
    sid = api.new_session()["session"]["id"]
    assert api.send(sid, "hello")["error"]["code"] == "no_cv"
    r = api.pick_cv(sid)
    assert r["ok"] and r["session"]["cv_name"] == "Juan_CV.docx" and r["session"]["title"] == "Juan_CV"
    assert r["warning"] is None
    assert api.set_advert(sid, "Looking for a Python engineer at Initech.")["session"]["has_advert"]
    assert api.send(sid, "write a letter")["error"]["code"] == "no_model"
    s = api.set_model(sid, provider, model)
    assert s["ok"] and s["session"]["model"] == model
    if key:
        assert api.send(sid, "write a letter")["error"]["code"] == "no_api_key"
        assert api.set_api_key(provider, key)["ok"]
        assert {p["id"]: p["has_key"] for p in api.get_state()["providers"]}[provider] is True

    sent = api.send(sid, "write a cover letter, my phone is 612345678")
    assert sent["ok"] and sent["message"]["role"] == "user"
    evt = win.wait("message")
    assert evt["session_id"] == sid and evt["message"]["role"] == "assistant"
    assert "[[PII" not in evt["message"]["content"] and evt["message"]["unmatched"] == []
    assert "Juan Perez" in evt["message"]["content"]
    # wait for session event reflecting generating False
    deadline = time.time() + 5
    while api._get(sid).generating and time.time() < deadline:
        time.sleep(0.01)

    assert api.export(sid, "docx")["error"]["code"] == "export_blocked"
    assert api.validate(sid)["ok"]
    v = win.wait("validation")["validation"]
    assert v["status"] in ("ok", "unbacked")
    ids = [i["id"] for i in v["items"]]
    if ids:
        assert api.export(sid, "docx")["error"]["code"] == "export_blocked"
        ack = api.acknowledge(sid, ids)
        assert ack["ok"] and all(i["acknowledged"] for i in ack["validation"]["items"])
    deadline = time.time() + 5
    while api._get(sid).validating and time.time() < deadline:
        time.sleep(0.01)
    assert api._get(sid).to_info()["can_export"] is True
    assert api.export(sid, "xls")["ok"] is False

    assert api.export(sid, "docx")["ok"]
    ev = win.wait("export")
    assert ev["ok"] and not ev["cancelled"] and ev["path"] == str(out), ev
    assert out.exists()
    d = Document(str(out))
    text = "\n".join(p.text for p in d.paragraphs)
    assert "[[PII" not in text and "Juan Perez" in text and "juan.perez@example.com" in text
    return sid, text


def test_e2e_cloud(env):
    api, win, client, out = env
    _run_flow(api, win, client, out, "groq", "llama-test", "sk-secret-123")
    assert client.calls
    for call in client.calls:
        sent = "\n".join(m["content"] for m in call["messages"])
        for v in PII:
            assert v.lower() not in sent.lower(), (v, sent[:200])
        assert "sk-secret-123" not in sent
    assert any(_PH.search(m["content"]) for c in client.calls for m in c["messages"])
    # no key leaks in any emitted event
    assert "sk-secret-123" not in json.dumps(win.events)


def test_e2e_local(env):
    api, win, client, out = env
    _run_flow(api, win, client, out, "local", "llama-local", None)
    sent = "\n".join(m["content"] for c in client.calls for m in c["messages"])
    assert "Juan Perez" in sent  # local gets original text


def test_cloud_fail_closed_when_detection_fails(env, monkeypatch):
    api, win, client, out = env

    def boom(text, model, progress=None):
        raise anonymisation.LocalModelUnavailable("down")

    monkeypatch.setattr(anonymisation, "_local_model_named_entities", boom)
    sid = api.new_session()["session"]["id"]
    api.pick_cv(sid)
    api.set_model(sid, "groq", "m")
    api.set_api_key("groq", "k")
    assert api.send(sid, "hi")["ok"]
    e = win.wait("error")
    assert e["error"]["code"] == "local_model_unavailable"
    assert client.calls == []  # nothing left the machine


def test_sessions_parallel_isolated(env):
    api, win, client, out = env
    a = api.new_session()["session"]["id"]
    b = api.new_session()["session"]["id"]
    api.pick_cv(a)
    api.set_advert(a, "advert A")
    api.set_model(a, "local", "m")
    assert api.send(b, "x")["error"]["code"] == "no_cv"
    assert api.get_messages(b)["messages"] == []
    assert api._get(b).cv_text == "" and api._get(b).advert_text == ""
    api.send(a, "hi")
    win.wait("message")
    assert api.get_messages(b)["messages"] == []
    assert len(api.get_messages(a)["messages"]) == 2
    assert api.close_session(a)["ok"]
    assert api.get_messages(a)["error"]["code"] == "unknown_session"
    assert api.get_messages(b)["ok"]


def test_cancel_discards_result(env):
    api, win, client, out = env
    gate = threading.Event()
    orig = client._create

    def slow(**kw):
        gate.wait(5)
        return orig(**kw)

    client.chat.completions.create = slow
    sid = api.new_session()["session"]["id"]
    api.pick_cv(sid)
    api.set_model(sid, "local", "m")
    api.send(sid, "hi")
    assert api.cancel(sid)["ok"]
    gate.set()
    time.sleep(0.3)
    assert not any(e["type"] == "message" for e in win.events)
    assert [m["role"] for m in api.get_messages(sid)["messages"]] == ["user"]
    assert api._get(sid).generating is False


def test_api_never_raises_on_garbage(env):
    api = env[0]
    for fn, args in [
        (api.get_messages, (None,)), (api.close_session, (123,)), (api.set_model, ("x", None, None)),
        (api.set_api_key, ("groq", None)), (api.set_api_key, ("nope", "k")), (api.set_advert, ({}, [])),
        (api.send, ([], 5)), (api.acknowledge, ("x", "notalist")), (api.export, (None, None)),
        (api.validate, (None,)), (api.pick_cv, (None,)), (api.list_models, (None,)),
        (api.list_models, ("groq",)), (api.set_anonymisation_model, (None,)),
    ]:
        r = fn(*args)
        assert isinstance(r, dict) and "ok" in r
        json.dumps(r)
        if not r["ok"]:
            assert set(r["error"]) == {"code", "detail"} and r["error"]["code"] in providers.ERROR_CODES


def test_ui_error_codes_translated():
    import pathlib
    js = (pathlib.Path(__file__).resolve().parent.parent / "ui" / "i18n.js").read_text(encoding="utf-8")
    for code in providers.ERROR_CODES:
        assert js.count(f"'err.{code}'") == 2, code


def test_public_api_has_no_object_attributes(env):
    api = env[0]
    public = [n for n in vars(api) if not n.startswith("_")]
    assert public == []
