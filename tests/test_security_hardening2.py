"""Security regression tests, set 2 (R-01 .. R-07)."""

import json
from types import SimpleNamespace

import pytest

from job_advisor import anonymisation as an
from job_advisor import prompts, providers, validation
from job_advisor.api import Backend
from conftest import CV


# ------------------------------------------------------------------ R-01

@pytest.mark.parametrize("doc,draft", [
    ("5 años de experiencia", "15 años de experiencia"),
    ("15 años de experiencia", "5 años de experiencia"),
    ("Mejora del 60% en ventas", "Mejora del 30% en ventas"),
    ("Ahorro de 2,5 millones", "Ahorro de 2,6 millones"),
])
def test_r01_changed_figures_rejected(doc, draft):
    assert validation.document_fidelity([doc], draft) is False


def test_r01_same_figures_accepted():
    assert validation.document_fidelity(
        ["Mejora del 30% en ventas durante 5 años"], "Mejora del 30% en ventas durante 5 años (2018-2022)")


# ------------------------------------------------------------------ R-02

class Win:
    def __init__(self, url):
        self.url, self.js = url, []

    def get_current_url(self):
        return self.url

    def evaluate_js(self, js):
        self.js.append(js)


def test_r02_emit_blocked_on_foreign_origin():
    b = Backend()
    w = Win("http://127.0.0.1:5000/index.html")
    b._set_window(w)
    b._pin_origin(w.url)
    b._emit({"type": "session"})
    assert len(w.js) == 1
    w.url = "https://evil.example/"
    b._emit({"type": "message", "message": {"content": "secret"}})
    w.url = None
    b._emit({"type": "message"})
    assert len(w.js) == 1


def test_r02_emit_without_url_api_keeps_working():
    b = Backend()
    got = []
    b._set_window(SimpleNamespace(evaluate_js=got.append))
    b._emit({"type": "session"})
    assert len(got) == 1


# ------------------------------------------------------------------ R-03

@pytest.mark.parametrize("dni", ["12345678Z", "12345678 Z", "12.345.678-Z", "12345678-Z",
                                 "X1234567L", "X-1234567-L", "x1234567l"])
def test_r03_dni_nie_variants(dni):
    key = {}
    out = an.anonymise_text(f"DNI {dni} fin", key)
    assert out.startswith("DNI [[PII:DNI:") and out.endswith("]] fin")
    assert list(key.values()) == [dni]  # one single entry: nothing chopped by _ID_RE/_PHONE_RE


def test_r03_dni_in_build_key_has_no_fragments(monkeypatch):
    monkeypatch.setattr(an, "_local_model_named_entities", lambda t, m, progress=None: [])
    key = an.build_key("DNI 12.345.678-Z y 12345678 Z", "m")
    assert sorted(key.values()) == ["12.345.678-Z", "12345678 Z"]


def test_r03_spaced_lowercase_letter_is_not_a_dni():
    t = "tengo 12345678 y mas"
    assert an._DNI_RE.search(t) is None


@pytest.mark.parametrize("iban", ["ES91 2100 0418 4502 0005 1332", "ES91-2100-0418-4502-0005-1332",
                                  "ES9121000418450200051332"])
def test_r03_iban_separators(iban):
    key = {}
    out = an.anonymise_text(f"IBAN {iban} ok", key)
    assert "2100" not in out and list(key.values()) == [iban]


# ------------------------------------------------------------------ R-04

def _person_key(monkeypatch):
    ents = an.EntityList(["Rosa Díaz", "Herbert Smith"])
    ents.people = ["Rosa Díaz", "Herbert Smith"]
    monkeypatch.setattr(an, "_local_model_named_entities", lambda t, m, progress=None: ents)
    return an.build_key("Rosa Díaz y Herbert Smith", "m")


def test_r04_loose_tokens_need_initial_capital(monkeypatch):
    key = _person_key(monkeypatch)
    assert "Rosa" in key.values() and "Smith" in key.values()
    assert "Herbert" not in key.values()  # app name never a loose token
    out = an.anonymise_text("Una rosa roja. Rosa vino. ROSA también. Usa Herbert.", key)
    assert "rosa roja" in out and "Herbert" in out
    assert "Rosa vino" not in out and "Una [[PII" not in out
    assert "ROSA" not in out  # upper-case initial still matches (case-insensitive rest)
    # the full name is still matched case-insensitively
    assert "rosa díaz" not in an.anonymise_text("hola rosa díaz", key).lower()


def test_r04_system_messages_untouched(monkeypatch):
    monkeypatch.setattr(an, "_local_model_named_entities", lambda t, m, progress=None: ["Herbert Smith", "Juan Perez"])
    from job_advisor.session import Session

    s = Session(provider="groq", cv_text=CV, anonymisation_model="q")
    msgs = [
        {"role": "system", "content": prompts.full_system_prompt()},
        {"role": "system", "content": prompts.EXPORT_SYSTEM_PROMPT},
        {"role": "user", "content": "Soy Juan Perez, mail juan.perez@example.com"},
    ]
    out = providers.outbound_messages(s, "groq", msgs)
    assert out[0]["content"] == prompts.full_system_prompt() and out[1]["content"] == prompts.EXPORT_SYSTEM_PROMPT
    assert "Juan Perez" not in out[2]["content"] and "example.com" not in out[2]["content"]


def test_r04_advert_lowercase_word_not_touched(monkeypatch):
    ents = an.EntityList(["Rosa Díaz"])
    ents.people = ["Rosa Díaz"]
    monkeypatch.setattr(an, "_local_model_named_entities", lambda t, m, progress=None: ents)
    from job_advisor.session import Session

    s = Session(provider="groq", cv_text="Rosa Díaz", anonymisation_model="q")
    # R-04: the substitution leaves the lowercase common word alone ...
    key = an.build_key("Rosa Díaz", "q")
    assert an.anonymise_text("Buscamos una rosa de calidad. Contacto: Rosa.", key).startswith(
        "Buscamos una rosa de calidad. Contacto: [[PII")
    # ... but since v2.1 (N-01 layer 3) the outbound gate blocks it (accepted false block).
    with pytest.raises(providers.ProviderError) as ei:
        providers.outbound_messages(s, "groq", [
            {"role": "user", "content": "Buscamos una rosa de calidad. Contacto: Rosa."}])
    assert ei.value.code == "pii_leak_blocked"
    out = providers.outbound_messages(s, "groq", [{"role": "user", "content": "Contacto: Rosa."}])
    assert "Contacto: [[PII" in out[0]["content"]


# ------------------------------------------------------------------ R-07

def test_r07_single_shared_http_client():
    a = an._local_client()
    b = an._local_client()
    p = providers.build_client("local", "")
    assert a._client is b._client is p._client is an.OLLAMA_HTTP_CLIENT
    assert an.OLLAMA_HTTP_CLIENT.trust_env is False
    assert providers.build_client("groq", "k")._client is not an.OLLAMA_HTTP_CLIENT
