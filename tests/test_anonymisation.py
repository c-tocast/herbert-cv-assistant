from types import SimpleNamespace

import pytest

from job_advisor import anonymisation as an
from conftest import CV, NAMES


def _client_returning(raw):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **k: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]))))


def test_restore_tolerant_and_unmatched():
    key = {"[[PII:NAME:0001]]": "Juan"}
    text, un = an.restore("Hola [[pii:name:0001]]'s y [[ PII : NAME : 1 ]] y [[PII:EMAIL:0009]]", key)
    assert text.startswith("Hola Juan's y Juan y ")
    assert un == ["[[PII:EMAIL:0009]]"]


def test_id_re_ignores_years():
    for t in ["2018-2022", "2019 2021", "1999.2005", "05-2020", "2018-22"]:
        assert an._ID_RE.findall(t) == [], t
    assert an._ID_RE.findall("ref 1234-5678")


def test_years_survive_anonymisation():
    out = an.anonymise_text("Worked 2018-2022 and 2019 2021", {})
    assert out == "Worked 2018-2022 and 2019 2021"


def test_redact_stable_between_calls(monkeypatch):
    monkeypatch.setattr(an, "_local_model_named_entities", lambda t, m, progress=None: list(NAMES))
    key = an.build_key(CV, "m")
    a1 = an.anonymise_text(CV, key)
    a2 = an.anonymise_text(CV, key)
    assert a1 == a2
    for v in key.values():
        assert v.lower() not in a1.lower()
    before = dict(key)
    an.anonymise_text("write to other@mail.org", key)
    assert all(key[k] == v for k, v in before.items()) and len(key) == len(before) + 1


def test_longest_first_and_case_insensitive():
    key = {"[[PII:NAME:0001]]": "Ana", "[[PII:NAME:0002]]": "Ana Lopez"}
    out = an.anonymise_text("ANA LOPEZ met Ana", key)  # bare token needs an initial capital (R-04)
    assert out == "[[PII:NAME:0002]] met [[PII:NAME:0001]]"


def test_restore_roundtrip(monkeypatch):
    monkeypatch.setattr(an, "_local_model_named_entities", lambda t, m, progress=None: list(NAMES))
    red, key = an.redact(CV, "m")
    assert an.restore(red, key) == (CV, [])


@pytest.mark.parametrize("raw", ["not json", "[]", '{"x": 1}', '{"names": "a"}', ""])
def test_entity_detection_fail_closed(monkeypatch, raw):
    monkeypatch.setattr(an, "_local_client", lambda timeout=60.0: _client_returning(raw))
    with pytest.raises(an.LocalModelUnavailable):
        an._local_model_named_entities("text", "m")


def test_entity_detection_empty_list_ok(monkeypatch):
    monkeypatch.setattr(an, "_local_client", lambda timeout=60.0: _client_returning('{"names": []}'))
    assert an._local_model_named_entities("text", "m") == []


def test_entity_detection_call_failure_fail_closed(monkeypatch):
    def boom(**k):
        raise ConnectionError("down")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom)))
    monkeypatch.setattr(an, "_local_client", lambda timeout=60.0: client)
    with pytest.raises(an.LocalModelUnavailable):
        an._local_model_named_entities("text", "m")


def test_default_model_prefers_qwen(monkeypatch):
    monkeypatch.setattr(an, "list_local_models", lambda: ["llama3", "my-qwen3:8b"])
    assert an.default_anonymisation_model() == "my-qwen3:8b"
    monkeypatch.setattr(an, "list_local_models", lambda: ["llama3", "phi"])
    assert an.default_anonymisation_model() == "llama3"
