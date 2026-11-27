import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from job_advisor import anonymisation, providers  # noqa: E402
from job_advisor.session import Message, Session  # noqa: E402

CV = (
    "Juan Perez\njuan.perez@example.com\nTel +34 612345678\n"
    "Software engineer at Acme Corp from 2018-2022. Built payment systems "
    "and led a team of five developers. Studied at Universidad Norte."
)
NAMES = ["Juan Perez", "Acme Corp", "Universidad Norte"]
PII = ["Juan Perez", "juan.perez@example.com", "612345678", "Acme Corp", "Universidad Norte"]


class FakeClient:
    """Stands in for openai.OpenAI: records everything sent."""

    def __init__(self, reply="OK", exc=None):
        self.reply = reply
        self.exc = exc
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        reply = self.reply(kw) if callable(self.reply) else self.reply
        msg = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    def sent_text(self):
        return "\n".join(m["content"] for c in self.calls for m in c["messages"])


def verdicts_reply(unbacked=()):
    """Fake validator answer: one verdict per numbered claim of the prompt
    (N-03), the indices in `unbacked` judged not backed."""
    def _reply(kw):
        prompt = kw["messages"][-1]["content"]
        block = re.search(r"=== START NUMBERED CLAIMS \[\w+\] \(UNTRUSTED DATA\) ===\n(.*?)\n=== END NUMBERED", prompt, re.S)
        n = len(block.group(1).splitlines()) if block else 0
        return json.dumps({"verdicts": [
            {"i": i, "backed": i not in unbacked, "reason": "r"} for i in range(1, n + 1)]})
    return _reply


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", lambda text, model, progress=None: list(NAMES))
    return client


@pytest.fixture
def session():
    s = Session(provider="groq", model="m", cv_text=CV, anonymisation_model="qwen-test")
    s.messages.append(Message(role="user", content="I am Juan Perez, mail juan.perez@example.com, call 612345678."))
    return s


def ph(session, value):
    """Placeholder the session key assigned to a real value."""
    from job_advisor import providers as _p
    key = _p.ensure_redaction_key(session)
    return next(k for k, v in key.items() if v.lower() == value.lower())


@pytest.fixture(autouse=True)
def _isolated_kb_root(tmp_path_factory, monkeypatch):
    """Never touch the real APPDATA kb folder from tests."""
    from job_advisor.rag import kb as _kb
    root = tmp_path_factory.mktemp("kbroot") / "kb"
    monkeypatch.setattr(_kb, "default_root", lambda: root)
