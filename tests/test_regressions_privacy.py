"""Security regressions (SEC-14..SEC-23). Everything offline."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import anthropic
import httpx2
import openai
import pytest

import app_desktop
from job_advisor import anonymisation as an
from job_advisor import prompts, providers, usage
from job_advisor.session import Message, Session
from conftest import CV, NAMES
from test_v3 import FakeAnthropic

ROOT = Path(__file__).resolve().parent.parent
SONNET = "claude-sonnet-5-5"
N = 20_000
LIMIT = 1.0


def _timed(text: str) -> float:
    t = time.perf_counter()
    an.anonymise_text(text, {})
    return time.perf_counter() - t


# ------------------------------------------------------------------ SEC-14 (ReDoS)

_WS = [" ", "\t", "\n", " \t\n", "\r\n"]
_LABELS = ["cp", "CP", "c.p.", "código postal", "Código  Postal", "cod. postal", "postal code", "zip", "ZIP"]


@pytest.mark.parametrize("label", _LABELS)
@pytest.mark.parametrize("ws", _WS)
def test_sec14_label_then_long_whitespace(label, ws):
    assert _timed(label + ws * N + "x") < LIMIT
    assert _timed(label + ws * N + ":" + ws * N + "x") < LIMIT


def test_sec14_label_colon_runs_and_repeated_labels():
    assert _timed("cp" + " :" * N) < LIMIT
    assert _timed("cp " * (N * 2)) < LIMIT
    assert _timed(("zip" + " " * 50) * 1000) < LIMIT


@pytest.mark.parametrize("ws", _WS)
def test_sec14_long_runs_between_city_words(ws):
    assert _timed("28013 Madrid" + ws * N + "Xy" + ws * N + "1") < LIMIT
    assert _timed("28013 Ab" + (ws + "de" + ws) * (N // 4) + "1") < LIMIT
    assert _timed("28013" + ws * N + "Xy") < LIMIT
    assert _timed("Madrid" + ws * N + "28013 x") < LIMIT
    assert _timed("Madrid," + ws * N + "28013 x") < LIMIT
    assert _timed("28013," + ws * N + "Madrid x") < LIMIT
    assert _timed("Calle" + ws * N + "x") < LIMIT
    assert _timed("Calle ab," + ws * N + "x") < LIMIT
    assert _timed("C/" + ws * N) < LIMIT


def test_sec14_exact_adversarial_input_from_the_audit():
    assert _timed("28013 Madrid" + " " * 20_000 + "Xy" + " " * 20_000 + "1") < LIMIT
    assert _timed("cp" + "\n" * 50_000 + "x") < LIMIT


@pytest.mark.parametrize("ch", [".", "-", "0", "1", "9", ",", ";", ":", "'", "a", "A", "(", "/"])
def test_sec14_runs_of_dots_dashes_digits(ch):
    assert _timed("28013 Madrid" + ch * 50_000) < LIMIT
    assert _timed(ch * 50_000 + "28013 Madrid") < LIMIT
    assert _timed("cp " + ch * 50_000) < LIMIT
    assert _timed("Madrid " + ch * 50_000) < LIMIT
    assert _timed("Calle " + ch * 50_000) < LIMIT


def test_sec14_repeated_tokens():
    assert _timed("A." * 25_000) < LIMIT
    assert _timed("Madrid, " * 6000 + "28013 x") < LIMIT
    assert _timed("12345 " * 8000) < LIMIT
    assert _timed("28013 Ab " * 5000) < LIMIT
    assert _timed("Calle a" + ",1" * 20_000) < LIMIT
    assert _timed("Av. " * 12_000) < LIMIT
    assert _timed("Calle Calle " * 4000 + ",") < LIMIT


def test_sec14_all_structured_patterns_linear():
    """Every pattern of _structured_patterns on the same hostile inputs."""
    texts = [" " * 50_000 + "1", "1" * 50_000, "a" * 50_000, "-" * 50_000, ". " * 25_000,
             "1 " * 25_000, "a@" * 25_000, "ES12 " * 10_000, "12.345.678" * 5000,
             "www." * 12_000, "linkedin.com/in/" + "a" * 50_000, "+34 " * 12_000]
    checked = 0
    for rx, _ in an._structured_patterns({}):
        if not hasattr(rx, "pattern"):
            continue
        checked += 1
        for text in texts:
            t = time.perf_counter()
            rx.sub("x", text)
            assert time.perf_counter() - t < LIMIT, (rx.pattern[:50], text[:20])
    assert checked >= 10


@pytest.mark.parametrize("text,cp", [
    ("CP 28013", "28013"), ("C.P.: 28013", "28013"), ("Código postal 28013", "28013"),
    ("Postal code: 28013", "28013"), ("ZIP\n28013", "28013"), ("cp   :   28013", "28013"),
    ("28013 Madrid", "28013"), ("Calle Mayor 12, 28013 Madrid", "28013"),
    ("28013 San Sebastián de Reyes.", "28013"), ("Madrid, 28013", "28013"),
])
def test_sec14_existing_detection_kept(text, cp):
    key: dict = {}
    out = an.anonymise_text(text, key)
    assert cp not in out and any(cp in v for v in key.values())


# ------------------------------------------------------------------ SEC-23

@pytest.mark.parametrize("text,cp", [
    ("28013, Madrid", "28013"), ("Vivo en 28013, Madrid.", "28013"),
    ("28013, Madrid, España", "28013"), ("28013, Madrid España", "28013"),
    ("Madrid 28013 España", "28013"), ("Madrid 28013 Spain", "28013"),
    ("Madrid, 28013 España", "28013"), ("08001, Barcelona", "08001"),
    ("Lives in Madrid 28013 Spain.", "28013"),
])
def test_sec23_postcode_detected_outside_street_context(text, cp):
    key: dict = {}
    out = an.anonymise_text(text, key)
    assert cp not in out, out
    assert cp in key.values()


@pytest.mark.parametrize("text", [
    "3 projects, 41000 users", "50000 Euros", "28013.50", "Salary 28000 euros",
    "Total 28013 Euros", "Revenue of 41000 users", "He managed 12345 items.",
    "In 2018, Madrid hosted it", "28013.50 Euros",
])
def test_sec23_numbers_stay_untouched(text):
    key: dict = {}
    assert an.anonymise_text(text, key) == text
    assert not any(v.isdigit() for v in key.values())


# ------------------------------------------------------------------ SEC-15 / 18 / 19

def _clients():
    return {
        "anthropic": providers.ANTHROPIC_HTTP_CLIENT,
        "openai-cloud": providers.OPENAI_CLOUD_HTTP_CLIENT,
        "ollama": an.OLLAMA_HTTP_CLIENT,
    }


@pytest.mark.parametrize("name", ["anthropic", "openai-cloud", "ollama"])
def test_sec15_shared_clients_no_env_no_redirects(name):
    c = _clients()[name]
    assert c._trust_env is False
    assert c._mounts == {}
    assert c.follow_redirects is False


def test_sec15_cloud_clients_are_the_shared_instances():
    for pid in ("groq", "google"):
        c = providers.build_client(pid, "k")
        assert c._client is providers.OPENAI_CLOUD_HTTP_CLIENT
    assert providers.build_client("local", "")._client is an.OLLAMA_HTTP_CLIENT


def test_sec18_anthropic_client_is_shared_not_per_call():
    a = providers.build_client("anthropic", "k1")
    b = providers.build_client("anthropic", "k2")
    assert a._client is b._client is providers.ANTHROPIC_HTTP_CLIENT
    assert isinstance(a._client, httpx2.Client)
    assert providers.ANTHROPIC_HTTP_CLIENT.is_closed is False


def test_sec15_environment_ignored_in_fresh_interpreter(tmp_path):
    """The shared clients are built at import time: check with the env already set."""
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from job_advisor import providers, anonymisation as an\n"
        "for c in (providers.ANTHROPIC_HTTP_CLIENT, providers.OPENAI_CLOUD_HTTP_CLIENT, an.OLLAMA_HTTP_CLIENT):\n"
        "    assert c._trust_env is False and c._mounts == {} and c.follow_redirects is False\n"
        "for pid in ('groq', 'google', 'local', 'anthropic'):\n"
        "    cl = providers.build_client(pid, 'k')\n"
        "    assert cl._client._mounts == {} and cl._client._trust_env is False\n"
        "print('OK')\n"
    )
    env = {
        "HTTPS_PROXY": "http://proxy.invalid:3128", "HTTP_PROXY": "http://proxy.invalid:3128",
        "ALL_PROXY": "http://proxy.invalid:3128", "https_proxy": "http://proxy.invalid:3128",
        "SSL_CERT_FILE": str(tmp_path / "missing.pem"), "SSL_CERT_DIR": str(tmp_path / "missing"),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""), "PATH": os.environ.get("PATH", ""),
    }
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr


def test_sec15_in_process_env_does_not_create_mounts(monkeypatch, tmp_path):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    for pid in ("groq", "google", "anthropic", "local"):
        c = providers.build_client(pid, "k")
        assert c._client._mounts == {} and c._client._trust_env is False
        assert c._client.follow_redirects is False


def test_sec19_no_redirect_followed():
    def handler(request):
        return httpx2.Response(302, headers={"location": "http://evil.invalid/x"})

    c = openai.DefaultHttpxClient(
        trust_env=False, follow_redirects=False, transport=httpx2.MockTransport(handler))
    assert c.get("https://example.invalid/").status_code == 302


# ------------------------------------------------------------------ SEC-16

def test_sec16_worst_case_formula():
    # 2.5 chars/token, input at 1.25x, output at the output price
    assert usage.CHARS_PER_TOKEN == 2.5
    haiku = usage.worst_case_cost("claude-haiku-5-5", 2500, 1000)
    assert haiku == pytest.approx((1000 * 0.10 * 1.25 + 1000 * 0.50) / 1e6)
    sonnet = usage.worst_case_cost(SONNET, 2500, 1000)
    assert sonnet == pytest.approx((1000 * 2.0 * 1.25 + 1000 * 10.0) / 1e6)


def test_sec16_fallback_models_use_highest_prices():
    w = usage.worst_case_cost(SONNET, 2500, 1000, fallback=True)
    assert w == pytest.approx((1000 * 4.0 * 1.25 + 1000 * 20.0) / 1e6)
    assert w > usage.worst_case_cost(SONNET, 2500, 1000)


def test_sec16_reserve_uses_fallback_pricing():
    t = usage.UsageTracker(budget_usd=10)
    plain = t.reserve(SONNET, 5000, 16000)
    t.release(plain)
    high = t.reserve(SONNET, 5000, 16000, fallback=True)
    assert high > plain


def test_sec16_book_estimate():
    t = usage.UsageTracker()
    t.book_estimate(0.1)
    t.book_estimate(0.05)
    assert t.cost == pytest.approx(0.15)
    for bad in (-1, 0, float("nan"), float("inf"), "x", None):
        t.book_estimate(bad)
    assert t.cost == pytest.approx(0.15)


def test_sec16_default_budget_allows_a_sonnet_chat_turn():
    """12k-char CV + advert, system prompt, max_tokens 16000: ~0.36 < 0.50."""
    chars = len(prompts.full_system_prompt()) + 12_000 + 3_000 + 500
    t = usage.UsageTracker()  # 0.50
    reserved = t.reserve(SONNET, chars, providers.TASK_PARAMS["chat"]["max_tokens"], fallback=True)
    assert 0.3 < reserved < usage.DEFAULT_BUDGET_USD


@pytest.fixture
def anth(monkeypatch):
    client = FakeAnthropic()
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    monkeypatch.setattr(an, "_local_model_named_entities", lambda t, m, progress=None: list(NAMES))
    return client


@pytest.fixture
def asession():
    s = Session(provider="anthropic", model=SONNET, cv_text=CV,
                advert_text="Backend developer at Initech.", anonymisation_model="qwen-test")
    s.messages.append(Message(role="user", content="Write a cover letter."))
    return s


def _req():
    return httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize("make", [
    lambda: anthropic.APITimeoutError(request=_req()),
    lambda: anthropic.APIConnectionError(request=_req()),
])
def test_sec16_timeout_or_connection_books_the_reserved_estimate(anth, asession, make):
    anth.exc = make()
    asession.usage.set_budget(5.0)
    with pytest.raises(providers.ProviderError) as e:
        providers.generate_reply(asession, "anthropic", SONNET, "k")
    assert e.value.code == "connection"
    assert asession.usage.cost > 0.3  # booked, not 0
    assert asession.usage.reserved == pytest.approx(0)


def test_sec16_other_errors_book_nothing(anth, asession):
    resp = httpx2.Response(500, request=_req())
    anth.exc = anthropic.InternalServerError("boom", response=resp, body=None)
    with pytest.raises(providers.ProviderError):
        providers.generate_reply(asession, "anthropic", SONNET, "k")
    assert asession.usage.cost == 0


def test_sec16_repeated_timeouts_exhaust_the_budget(anth, asession):
    anth.exc = anthropic.APITimeoutError(request=_req())
    last = None
    for _ in range(3):
        try:
            providers.generate_reply(asession, "anthropic", SONNET, "k")
        except providers.ProviderError as e:
            last = e
    assert last is not None and last.code == "budget_exceeded"


# ------------------------------------------------------------------ SEC-17

def test_sec17_configure_logging_sets_levels_and_forces_basicconfig():
    root = logging.getLogger()
    saved_level, saved_handlers = root.level, root.handlers[:]
    names = ("anthropic", "openai", "httpx2", "httpcore2")
    saved = {n: logging.getLogger(n).level for n in names}
    try:
        for n in names:
            logging.getLogger(n).setLevel(logging.DEBUG)
        root.setLevel(logging.DEBUG)
        marker = logging.StreamHandler()
        root.addHandler(marker)
        app_desktop.configure_logging()
        for n in names:
            assert logging.getLogger(n).level == logging.WARNING
        assert root.level == logging.WARNING
        assert marker not in root.handlers  # force=True replaced the handlers
        assert not logging.getLogger("httpx2").isEnabledFor(logging.DEBUG)
    finally:
        for h in root.handlers[:]:
            root.removeHandler(h)
        for h in saved_handlers:
            root.addHandler(h)
        root.setLevel(saved_level)
        for n, lv in saved.items():
            logging.getLogger(n).setLevel(lv)


def test_sec17_main_calls_configure_logging_after_scrub():
    src = Path(app_desktop.__file__).read_text(encoding="utf-8")
    body = src[src.index("def main()"):]
    assert body.index("scrub_provider_env()") < body.index("configure_logging()")
    assert "force=True" in src


# ------------------------------------------------------------------ SEC-20

@pytest.mark.parametrize("text", [
    "=====", "<<<", ">>>", "<<<<<<", "=== ====", "a<<<b>>>c=====d", "<<", "===",
    "========================", ">><<>><<<===<<<<",
])
def test_sec20_neutralise_markers_idempotent(text):
    once = prompts.neutralise_markers(text)
    assert prompts.neutralise_markers(once) == once
    assert "===" not in once and "<<" not in once and ">>" not in once


def test_sec20_runs_are_spaced():
    assert prompts.neutralise_markers("=====") == "= = = = ="
    assert prompts.neutralise_markers("<<<") == "< < <"
    assert prompts.neutralise_markers(">>>>") == "> > > >"
    assert prompts.neutralise_markers("===") == "= = ="
    assert prompts.neutralise_markers("a == b < c > d") == "a == b < c > d"


# ------------------------------------------------------------------ SEC-22

def test_sec22_spec_resolves_skills_from_specpath():
    src = (ROOT / "herbert.spec").read_text(encoding="utf-8")
    assert 'Path(SPECPATH) / "job_advisor" / "skills_runtime"' in src
    assert "assert SKILL_FILES" in src
    head = src[:src.index("a = Analysis(")]
    ns = {"SPECPATH": str(ROOT)}
    exec(compile(head, "herbert.spec", "exec"), ns)  # our own spec file
    assert ns["SKILL_FILES"] and all(Path(p).is_absolute() for p in ns["SKILL_FILES"])
    ns2 = {"SPECPATH": str(ROOT / "tests")}  # wrong folder must fail the build
    with pytest.raises(AssertionError):
        exec(compile(head, "herbert.spec", "exec"), ns2)


# ------------------------------------------------------------------ SEC-21

def test_sec21_readme_accuracy():
    txt = (ROOT / "docs" / "TECHNICAL.md").read_text(encoding="utf-8")
    assert "cannot overspend" not in txt
    assert "estimate, not a guarantee" in txt
    assert "postal addresses and postcodes, and new names" not in txt
    assert "Spanish postcodes" in txt and "Spanish street addresses" in txt
    assert "ALL providers" in txt
    assert "40 000 characters, 30 pages" in txt and "`.md` and `.txt` allow 500 000" in txt
    assert "[REDACTED]" in txt


# ------------------------------------------------------------------ SEC-14: no whitespace bypass

_SPACES = [1, 6, 50, 5000]
_STREETS = ["Calle", "CALLE", "C/", "Av.", "Avda", "Avenida", "Plaza", "Pza.", "Paseo",
            "Ctra.", "Camino", "Ronda", "Travesía", "TRAVESÍA"]


@pytest.mark.parametrize("n", _SPACES)
@pytest.mark.parametrize("sep", [" ", "\t", " \t"])
@pytest.mark.parametrize("street", _STREETS)
def test_sec14c3_street_word_any_whitespace(street, sep, n):
    key: dict = {}
    out = an.anonymise_text(f"Vivo en {street}{sep * n}Mayor 5", key)
    assert "Mayor" not in out, out[:80]
    assert any("Mayor" in v for v in key.values())


@pytest.mark.parametrize("n", _SPACES)
def test_sec14c3_comma_then_whitespace_before_number(n):
    key: dict = {}
    out = an.anonymise_text("Calle Mayor," + " " * n + "12 3B", key)
    assert "Mayor" not in out and "12 3B" not in out, out[:80]


@pytest.mark.parametrize("n", _SPACES)
@pytest.mark.parametrize("label", ["CP", "C.P.", "c p", "Código postal", "Cod. postal", "Postal code", "ZIP"])
@pytest.mark.parametrize("sep", [" ", "\t", "\n", "\r\n"])
def test_sec14c3_label_to_postcode_any_whitespace(label, sep, n):
    for text in (f"{label}{sep * n}28013", f"{label}:{sep * n}28013", f"{label}{sep * n}:{sep * n}28013"):
        key: dict = {}
        out = an.anonymise_text(text, key)
        assert "28013" not in out, (text[:30], len(text))


def test_sec14c3_label_newlines_example():
    key: dict = {}
    assert "28013" not in an.anonymise_text("CP:\n\n\n28013", key)
    key = {}
    assert "28013" not in an.anonymise_text("CP:" + " " * 11 + "28013", key)


@pytest.mark.parametrize("n", _SPACES)
@pytest.mark.parametrize("text", [
    "28013{s}Madrid", "28013{s}San{s}Sebastián{s}de{s}Reyes.", "Madrid,{s}28013", "madrid{s},{s}28013",
    "Madrid{s}28013", "Madrid{s}28013{s}España", "28013{s},{s}Madrid", "28013{s},{s}Madrid{s}España",
    "Madrid({s}28013",
])
def test_sec14c3_city_to_postcode_any_whitespace(text, n):
    s = " " * n
    t = text.replace("{s}", s)
    key: dict = {}
    out = an.anonymise_text(t, key)
    assert "28013" not in out, (text, n)


def test_sec14c3_whitespace_timing_matrix():
    worst = 0.0
    for street in _STREETS:
        for ws in (" ", "\t"):
            worst = max(worst, _timed(street + ws * 50_000 + "Mayor 5"), _timed((street + ws * 50) * 1000))
    for label in _LABELS:
        for ws in _WS:
            worst = max(worst, _timed(label + ws * 50_000 + "28013"), _timed((label + ":" + ws * 20) * 2000))
    for t in ("28013" + " " * 50_000 + "Madrid", "Madrid" + " " * 50_000 + "28013",
              "Madrid," + " " * 50_000 + "28013", "28013," + " " * 50_000 + "Madrid",
              "Calle" + " " * 50_000, "Calle a," + " " * 50_000, "CP" + " " * 25_000 + ":" + " " * 25_000):
        worst = max(worst, _timed(t))
    assert worst < LIMIT, worst
