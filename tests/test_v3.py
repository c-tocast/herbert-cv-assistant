"""Herbert v3: Anthropic provider, usage/budget, Herbert-only skills, local RAG.
No network: the anthropic client, Ollama embeddings and dialogs are mocked."""

import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx2 as httpx
import numpy as np
import pytest
import anthropic

from job_advisor import anonymisation, docgen, prompts, providers, skills_loader, usage, validation
from job_advisor.api import Backend, PUBLIC_METHODS, make_api_functions
from job_advisor.rag import bm25, chunker, embeddings, retriever, store
from job_advisor.rag import kb as kbmod
from job_advisor.rag.kb import KbError, KnowledgeBase
from job_advisor.session import Message, Session
from conftest import CV, NAMES, PII, FakeClient, verdicts_reply


# ------------------------------------------------------------------ fakes

def _usage(i=1000, o=500, r=0, w=0):
    return SimpleNamespace(input_tokens=i, output_tokens=o,
                           cache_read_input_tokens=r, cache_creation_input_tokens=w)


class FakeAnthropic:
    """Stands in for anthropic.Anthropic: records every request."""

    def __init__(self, reply="OK", stop_reason="end_turn", usage_=None, exc=None):
        self.reply, self.stop_reason, self.exc = reply, stop_reason, exc
        self.usage_ = usage_ or _usage()
        self.calls = []  # (endpoint, kwargs)
        self.messages = SimpleNamespace(create=self._make("messages"))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._make("beta")))

    def _make(self, endpoint):
        def create(**kw):
            self.calls.append((endpoint, kw))
            if self.exc:
                raise self.exc
            text = self.reply(kw) if callable(self.reply) else self.reply
            return SimpleNamespace(
                content=[SimpleNamespace(type="thinking", thinking="SECRET-THINKING"),
                         SimpleNamespace(type="text", text=text),
                         SimpleNamespace(type="fallback")],
                stop_reason=self.stop_reason, usage=self.usage_)
        return create

    @property
    def kw(self):
        return self.calls[-1][1]

    def sent_text(self):
        out = []
        for _, kw in self.calls:
            out += [b["text"] for b in kw.get("system", [])]
            for m in kw["messages"]:
                c = m["content"]
                out += [c] if isinstance(c, str) else [b["text"] for b in c]
        return "\n".join(out)


@pytest.fixture
def anth(monkeypatch):
    client = FakeAnthropic()
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", lambda t, m, progress=None: list(NAMES))
    return client


@pytest.fixture
def asession():
    s = Session(provider="anthropic", model="claude-sonnet-5-5", cv_text=CV,
                advert_text="Backend developer at Initech. Python and SQL.",
                anonymisation_model="qwen-test")
    s.messages.append(Message(role="user", content="Write a cover letter. I am Juan Perez, 612345678."))
    return s


# ------------------------------------------------------------------ provider basics

def test_provider_registered_and_models():
    p = providers.PROVIDERS["anthropic"]
    assert (p.label, p.cloud, p.kind) == ("Anthropic (Claude)", True, "anthropic")
    assert providers.PROVIDERS["groq"].kind == "openai"
    assert providers.list_models("anthropic", "k") == ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"]
    with pytest.raises(providers.ProviderError) as e:
        providers.list_models("anthropic", "")
    assert e.value.code == "no_api_key"


def test_build_client_is_official_sdk():
    c = providers.build_client("anthropic", "sk-test")
    assert isinstance(c, anthropic.Anthropic) and c.max_retries == 2


def test_anthropic_payload_is_anonymised(anth, asession):
    anth.reply = lambda kw: "Hello " + next(
        k for k, v in asession.redaction_key.items() if v == "Juan Perez")
    text, _ = providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    low = anth.sent_text().lower()
    for v in PII:
        assert v.lower() not in low
    assert "[[PII:" in anth.sent_text()
    assert text == "Hello Juan Perez"  # restored with the key snapshot
    assert "SECRET-THINKING" not in text


def test_anthropic_fail_closed_when_ollama_down(anth, asession, monkeypatch):
    def down(t, m):
        raise anonymisation.LocalModelUnavailable("down")
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", down)
    with pytest.raises(Exception) as e:
        providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    assert providers.classify_exception(e.value)[0] == "local_model_unavailable"
    assert anth.calls == []


def test_anthropic_pii_leak_blocked(anth, asession, monkeypatch):
    monkeypatch.setattr(anonymisation, "key_value_leak", lambda text, key: True)
    with pytest.raises(providers.ProviderError) as e:
        providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    assert e.value.code == "pii_leak_blocked" and anth.calls == []


# ------------------------------------------------------------------ request structure / cache

def _cc_count(kw):
    n = 1 if "cache_control" in kw else 0
    n += sum("cache_control" in b for b in kw.get("system", []))
    for m in kw["messages"]:
        if isinstance(m["content"], list):
            n += sum("cache_control" in b for b in m["content"])
    return n


def test_request_structure_and_cache_breakpoints(anth, asession):
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    endpoint, kw = anth.calls[0]
    assert endpoint == "beta" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    assert kw["model"] == "claude-sonnet-5-5" and kw["max_tokens"] == 16000
    assert kw["output_config"] == {"effort": "medium"}
    for forbidden in ("thinking", "temperature", "budget_tokens"):
        assert forbidden not in kw
    assert all(m["role"] in ("user", "assistant") for m in kw["messages"])
    # system: list of text blocks, last one cached, contains the skills
    assert isinstance(kw["system"], list) and kw["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert kw["system"][-1]["text"] == prompts.full_system_prompt()
    # context block (CV + advert) cached; last turn is a plain string
    ctx = kw["messages"][0]["content"]
    assert ctx[0]["cache_control"] == {"type": "ephemeral"} and "USER CV:" in ctx[0]["text"]
    assert isinstance(kw["messages"][-1]["content"], str)
    assert kw["cache_control"] == {"type": "ephemeral"}  # automatic breakpoint
    assert _cc_count(kw) <= 4


def test_haiku_uses_plain_messages_endpoint(anth, asession):
    providers.generate_reply(asession, "anthropic", "claude-haiku-5-5", "k")
    assert anth.calls[0][0] == "messages" and "betas" not in anth.kw


def test_prefix_stable_across_turns(anth, asession):
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    asession.messages.append(Message(role="assistant", content="Draft"))
    asession.messages.append(Message(role="user", content="Make it shorter"))
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    (_, a), (_, b) = anth.calls
    assert json.dumps(a["system"]) == json.dumps(b["system"])
    assert json.dumps(a["messages"][0]) == json.dumps(b["messages"][0])
    assert len(b["messages"]) == 4 and b["messages"][-1]["content"] == "Make it shorter"


def test_context_nonce_per_session():
    s = Session(cv_text="cv", advert_text="ad")
    n1 = s.context_nonce("cv", "ad")
    assert n1 == s.context_nonce("cv", "ad") and n1.isalpha()
    assert s.context_nonce("cv2", "ad") != n1  # CV changed
    n3 = s.context_nonce("cv2", "ad")
    assert s.context_nonce("cv2", "ad2") != n3  # advert changed


def test_skills_in_system_prompt_for_all_providers(fake_client, session):
    providers.generate_reply(session, "groq", "m", "k")
    system = fake_client.calls[0]["messages"][0]["content"]
    assert system == prompts.full_system_prompt() and len(system) > len(prompts.SYSTEM_PROMPT)


# ------------------------------------------------------------------ tasks: validator / export

def test_validator_uses_haiku_low(anth, asession):
    anth.reply = verdicts_reply_anthropic()
    draft = Message(role="assistant", content="I led a team of five developers at Acme Corp. I built payment systems.")
    asession.messages.append(draft)
    res = validation.validate_draft(asession, draft, "anthropic", "claude-sonnet-5-5", "k")
    assert res.status in ("ok", "unbacked")
    endpoint, kw = anth.calls[0]
    assert endpoint == "messages" and kw["model"] == "claude-haiku-5-5"
    assert kw["output_config"] == {"effort": "low"} and kw["max_tokens"] == 8000
    assert "cache_control" not in kw and "system" not in kw


def verdicts_reply_anthropic(unbacked=()):
    fn = verdicts_reply(unbacked)
    return lambda kw: fn({"messages": [{"role": "user", "content": kw["messages"][-1]["content"]}]})


def test_export_uses_haiku_low(anth, asession):
    anth.reply = json.dumps({"kind": "cover_letter", "paragraphs": ["Hi"]})
    comp = providers.convert_draft_to_json(asession, "anthropic", "claude-opus-5-5", "k", "Draft text")
    endpoint, kw = anth.calls[0]
    assert endpoint == "messages" and kw["model"] == "claude-haiku-5-5" == comp.model
    assert kw["output_config"] == {"effort": "low"} and kw["max_tokens"] == 8000
    assert kw["system"][0]["text"] == prompts.EXPORT_SYSTEM_PROMPT
    docgen.parse_document(comp.text)


def test_text_blocks_only(anth, asession):
    anth.reply = "visible"
    comp = providers.complete(asession, "anthropic", "claude-haiku-5-5", "k",
                              [{"role": "user", "content": "hi"}], task="validator")
    assert comp.text == "visible"


def test_refusal_mapped(anth, asession):
    anth.stop_reason = "refusal"
    with pytest.raises(providers.ProviderError) as e:
        providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    assert providers.classify_exception(e.value)[0] == "refusal"
    assert asession.usage.requests == 1  # the call is still billed/recorded


# ------------------------------------------------------------------ usage / budget

def test_cost_table():
    u = _usage(1000, 500, 2000, 1000)
    assert usage.cost_usd("claude-sonnet-5-5", u) == pytest.approx(0.0097)
    assert usage.cost_usd("claude-haiku-5-5", u) == pytest.approx(0.000495)
    assert usage.cost_usd("claude-opus-5-5", u) == pytest.approx(0.0194)
    assert usage.cost_usd("unknown-model", u) == pytest.approx(0.0194)  # most expensive
    assert usage.PRICES["claude-haiku-5-5"].write == pytest.approx(0.125)


def test_usage_accumulates_and_event_shape(anth, asession):
    anth.usage_ = _usage(1000, 500, 2000, 1000)
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    u = asession.usage.to_dict()
    assert u["input_tokens"] == 2000 and u["output_tokens"] == 1000
    assert u["cache_read_tokens"] == 4000 and u["cache_write_tokens"] == 2000
    assert u["cost_usd"] == pytest.approx(0.0194) and u["requests"] == 2
    assert u["budget_usd"] == 0.50 and u["provider"] == "anthropic"
    assert asession.to_info()["usage"] == u


def test_openai_usage_tokens_cost_zero(fake_client, session):
    orig = fake_client._create

    def with_usage(**kw):
        r = orig(**kw)
        r.usage = SimpleNamespace(prompt_tokens=11, completion_tokens=7)
        return r
    fake_client.chat.completions.create = with_usage
    providers.generate_reply(session, "groq", "m", "k")
    u = session.usage.to_dict()
    assert (u["input_tokens"], u["output_tokens"], u["cost_usd"], u["provider"]) == (11, 7, 0.0, "groq")


def test_budget_blocks_when_spent(anth, asession):
    asession.usage.set_budget(0.62)  # SEC-16: Sonnet reserves at the highest table price (~0.33)
    anth.usage_ = _usage(1000, 15000)  # 0.152 per call
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")  # 0.304 spent, +0.33 reserved > 0.62
    n = len(anth.calls)
    with pytest.raises(providers.ProviderError) as e:
        providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    assert e.value.code == "budget_exceeded" and len(anth.calls) == n


def test_budget_blocks_on_estimate(anth, asession):
    asession.usage.set_budget(0.0001)  # a ~1k token prompt on Sonnet costs > this
    with pytest.raises(providers.ProviderError) as e:
        providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    assert e.value.code == "budget_exceeded" and anth.calls == []
    assert usage.estimate_input_cost("claude-sonnet-5-5", 3500) == pytest.approx(0.0028)


def test_budget_does_not_apply_to_other_providers(fake_client, session):
    session.usage.set_budget(0.0001)
    providers.generate_reply(session, "groq", "m", "k")  # no exception


def test_valid_budget():
    for bad in (0, -1, 100.01, float("nan"), float("inf"), True, "1", None):
        assert usage.valid_budget(bad) is None
    assert usage.valid_budget(0.01) == 0.01 and usage.valid_budget(100) == 100.0


# ------------------------------------------------------------------ exception mapping

def _resp(code):
    return httpx.Response(code, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))


@pytest.mark.parametrize("exc,code", [
    (anthropic.RateLimitError("m", response=_resp(429), body=None), "rate_limit"),
    (anthropic.AuthenticationError("m", response=_resp(401), body=None), "no_api_key"),
    (anthropic.PermissionDeniedError("m", response=_resp(403), body=None), "no_api_key"),
    (anthropic.NotFoundError("m", response=_resp(404), body=None), "model_unavailable"),
    (anthropic.BadRequestError("m", response=_resp(400), body=None), "model_unavailable"),
    (anthropic.APIStatusError("m", response=_resp(529), body=None), "connection"),
    (anthropic.APITimeoutError(request=_resp(200).request), "connection"),
    (anthropic.APIConnectionError(request=_resp(200).request), "connection"),
])
def test_anthropic_exception_mapping(exc, code, anth, asession):
    assert providers.classify_exception(exc)[0] == code
    anth.exc = exc
    with pytest.raises(providers.ProviderError) as e:
        providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k")
    assert e.value.code == code


def test_new_error_codes_known():
    for c in ("budget_exceeded", "invalid_budget", "kb_unsupported_file", "kb_too_large",
              "kb_failed", "embed_model_unavailable", "refusal", "pii_leak_blocked"):
        assert c in providers.ERROR_CODES


# ------------------------------------------------------------------ skills loader

def test_skills_loader_content_and_determinism():
    skills_loader.load_skills(refresh=True)
    text = skills_loader.load_skills()
    assert text and text == skills_loader.load_skills(refresh=True)
    assert "---" not in text and "name:" not in text  # frontmatter stripped
    assert len(text) < 4800  # ~1200 tokens
    files = sorted(p.name for p in skills_loader.skills_dir().glob("*.md"))
    assert files == sorted(files) and len(files) >= 4
    assert text.index("CV writing") < text.index("Cover letter")  # filename order


def test_skills_loader_never_leaves_package(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("home directory accessed")
    monkeypatch.setattr(Path, "home", boom)
    monkeypatch.setattr("os.path.expanduser", boom)
    seen = []
    real_glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, pat: (seen.append(self), real_glob(self, pat))[1])
    assert skills_loader.load_skills(refresh=True)
    pkg = Path(skills_loader.__file__).resolve().parent
    assert all(pkg in p.resolve().parents or p.resolve() == pkg / "skills_runtime" for p in seen)
    assert skills_loader.skills_dir().resolve().parent == pkg
    src = Path(skills_loader.__file__).read_text(encoding="utf-8")
    assert ".agents" not in src and "expanduser" not in src and "home()" not in src
    for f in pkg.glob("skills_runtime/*.md"):
        assert ".agents" not in f.read_text(encoding="utf-8")


# ------------------------------------------------------------------ RAG: units

LONG = " ".join(f"word{i}" for i in range(400))


def test_chunker_headings_size_overlap():
    md = "# Guide\n\nIntro paragraph.\n\n## CV\n\n" + LONG + "\n\n## Letter\n\nShort note.\n"
    chunks = chunker.chunk_text(md, "guide.md")
    titles = [c.title for c in chunks]
    assert titles[0] == "Guide" and "Guide > CV" in titles and titles[-1] == "Guide > Letter"
    assert all(len(c.text) <= 710 for c in chunks)
    cv = [c for c in chunks if c.title == "Guide > CV"]
    assert len(cv) >= 3
    assert cv[0].text.split()[-1] in cv[1].text[:120]  # ~100 chars of overlap
    assert chunker.chunk_text("plain text only", "notes.txt")[0].title == "notes"
    assert chunker.chunk_text("ｆｕｌｌ　ｗｉｄｔｈ", "a.txt")[0].text == "full width"  # NFKC


def test_bm25_accents_stopwords():
    assert bm25.tokenize("The currículum de la Señora") == ["curriculum", "senora"]
    docs = [bm25.tokenize(t) for t in ("carta de presentación", "salary negotiation tips", "cooking")]
    idx = bm25.BM25(docs)
    hits = idx.search(bm25.tokenize("PRESENTACION carta"))
    assert hits and hits[0][0] == 0 and all(i != 2 for i, _ in hits)


def test_rrf_fusion():
    fused = retriever.rrf([[1, 2, 3], [3, 1]])
    assert [d for d, _ in fused] == [1, 3, 2]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_snippet_token_cap():
    big = [retriever.Hit(chunker.Chunk("d.md", f"T{i}", "x" * 1500), 1.0) for i in range(4)]
    snips = retriever.cap_snippets(big)
    assert sum(len(t) + len(x) for t, x in snips) <= retriever.SNIPPET_CHARS_CAP
    assert 1 <= len(snips) < 4


def _bow_vector(text, dim=256):
    v = np.zeros(dim, dtype=np.float32)
    for t in bm25.tokenize(text):
        v[hash_stable(t) % dim] += 1
    return v


def hash_stable(t):
    return sum((i + 1) * ord(c) for i, c in enumerate(t))


class FakeEmbedClient:
    def __init__(self, fail=None):
        self.texts = []
        self.fail = fail
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, model, input):
        assert model == "bge-m3"
        if self.fail:
            raise self.fail
        self.texts += list(input)
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=_bow_vector(t).tolist())
                                     for i, t in enumerate(input)])


DOCS = {
    "cover_letters.md": "# Cover letters\n\nA cover letter should open with the role, the company and one concrete "
                        "reason. Keep the cover letter to three paragraphs with achievements and motivation. "
                        "Template contact: juan.perez@example.com\n",
    "salary.md": "# Salary\n\nNegotiate salary with market data and total compensation. Ask for the range early.\n",
    "interviews.txt": "Interview preparation: rehearse stories about conflict, leadership and failure.\n",
    "ats.md": "# ATS\n\nUse plain headings, avoid tables and columns so the parser reads every section.\n",
}


@pytest.fixture
def kb(tmp_path, monkeypatch):
    client = FakeEmbedClient()
    monkeypatch.setattr(embeddings, "make_client", lambda timeout=60.0: client)
    base = KnowledgeBase(tmp_path / "kb", spawn=lambda fn: fn())
    base.client = client
    src = tmp_path / "src"
    src.mkdir()
    paths = []
    for name, body in DOCS.items():
        (src / name).write_text(body, encoding="utf-8")
        paths.append(str(src / name))
    base.add_files(paths)
    base.index_now()
    return base


QUERY = "please write a cover letter for the role, with achievements and motivation"


def test_kb_hybrid_retrieval_and_persistence(kb):
    st = kb.status()
    assert st["docs"] == 4 and st["chunks"] >= 4 and st["embed_available"] is True
    assert st["indexing"] is False and st["last_error"] is None and st["embed_model"] == "bge-m3"
    hits = kb.search(QUERY, 4)
    assert hits and hits[0][0] == "Cover letters"
    assert sum(len(t) + len(x) for t, x in hits) <= 3000
    assert kb.search("quantum chromodynamics lattice gauge", 4) == []  # a miss returns nothing
    with np.load(kb.index_dir / "index.npz", allow_pickle=False) as z:  # no pickle needed
        assert set(z.files) == {"meta", "hashes", "vectors"}
        assert z["vectors"].shape[0] == st["chunks"]
        assert np.allclose(np.linalg.norm(z["vectors"], axis=1), 1.0, atol=1e-5)
    fresh = KnowledgeBase(kb.root)  # reload from disk
    assert fresh.status()["chunks"] == st["chunks"] and fresh.search(QUERY, 2)


def test_kb_reindex_embeds_only_new_chunks(kb, tmp_path):
    n = len(kb.client.texts)
    assert n == kb.status()["chunks"]
    kb.index_now()
    assert len(kb.client.texts) == n  # cache by sha256: nothing re-embedded
    extra = tmp_path / "extra.md"
    extra.write_text("# Extra\n\nA brand new note about references and referees.\n", encoding="utf-8")
    kb.add_files([str(extra)])
    kb.index_now()
    assert len(kb.client.texts) == n + 1


def test_kb_bm25_fallback_when_embeddings_unavailable(tmp_path, monkeypatch):
    client = FakeEmbedClient(fail=embeddings.EmbeddingUnavailable("x"))
    monkeypatch.setattr(embeddings, "make_client", lambda timeout=60.0: client)
    base = KnowledgeBase(tmp_path / "kb", spawn=lambda fn: fn())
    f = tmp_path / "c.md"
    f.write_text(DOCS["cover_letters.md"] + "\n" + DOCS["salary.md"] * 3, encoding="utf-8")
    base.add_files([str(f)])
    base.index_now()
    st = base.status()
    assert st["embed_available"] is False and st["last_error"] == "embed_model_unavailable"
    assert st["chunks"] >= 1 and base.search(QUERY, 4)  # BM25 only still answers


def test_kb_openai_errors_map_to_unavailable():
    err = embeddings.EmbeddingUnavailable
    c = FakeEmbedClient(fail=__import__("openai").APIConnectionError(request=httpx.Request("POST", "http://x")))
    with pytest.raises(err):
        embeddings.embed_texts(["a"], client=c)


def test_kb_query_embedding_failure_falls_back(kb, monkeypatch):
    kb.client.fail = embeddings.EmbeddingUnavailable("gone")
    assert kb.search(QUERY, 4)  # BM25 still works
    assert kb.status()["embed_available"] is False
    assert kb.status()["last_error"] == "embed_model_unavailable"


def test_kb_add_files_rules(tmp_path):
    base = KnowledgeBase(tmp_path / "kb")
    a = tmp_path / "My&Note.md"
    a.write_text("hello", encoding="utf-8")
    assert base.add_files([str(a)]) == ["My_Note.md"]
    assert base.add_files([str(a)]) == ["My_Note_1.md"]  # never overwrites
    assert (base.docs_dir / "My_Note.md").read_text() == "hello"
    bad = tmp_path / "x.exe"
    bad.write_text("x")
    with pytest.raises(KbError) as e:
        base.add_files([str(a), str(bad)])
    assert e.value.code == "kb_unsupported_file" and len(list(base.docs_dir.iterdir())) == 2
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * (10 * 1024 * 1024 + 1))
    with pytest.raises(KbError) as e:
        base.add_files([str(big)])
    assert e.value.code == "kb_too_large"
    assert kbmod.sanitise_name("../../etc/passwd.md") == "passwd.md"
    assert kbmod.sanitise_name("CON.txt") == "_CON.txt"


def test_kb_doc_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(kbmod, "MAX_DOCS", 2)
    base = KnowledgeBase(tmp_path / "kb")
    files = []
    for i in range(3):
        f = tmp_path / f"d{i}.md"
        f.write_text("x")
        files.append(str(f))
    with pytest.raises(KbError) as e:
        base.add_files(files)
    assert e.value.code == "kb_failed"
    assert base.add_files(files[:2]) and not (len(base._doc_files()) > 2)


def test_kb_pdf_docx_use_ingestion(tmp_path, monkeypatch):
    from docx import Document
    d = Document()
    d.add_paragraph("Resume advice about quantified achievements and strong verbs.")
    f = tmp_path / "advice.docx"
    d.save(f)
    monkeypatch.setattr(embeddings, "make_client", lambda timeout=60.0: FakeEmbedClient())
    base = KnowledgeBase(tmp_path / "kb", spawn=lambda fn: fn())
    base.add_files([str(f)])
    base.index_now()
    assert base.status()["chunks"] == 1 and base.status()["last_error"] is None


def test_kb_clear(kb):
    assert kb.status()["docs"] == 4
    kb.clear()
    st = kb.status()
    assert st["docs"] == 0 and st["chunks"] == 0 and not list(kb.root.iterdir())
    assert kb.search(QUERY, 4) == []


def test_kb_indexing_events_and_thread_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "make_client", lambda timeout=60.0: FakeEmbedClient())
    events, jobs = [], []
    base = KnowledgeBase(tmp_path / "kb", emit=events.append, spawn=jobs.append)
    f = tmp_path / "a.md"
    f.write_text(DOCS["salary.md"], encoding="utf-8")
    base.add_files([str(f)])
    assert base.reindex_async() is True and base.reindex_async() is False  # already indexing
    assert events[0]["indexing"] is True
    jobs[0]()
    assert events[-1]["indexing"] is False and events[-1]["chunks"] >= 1
    assert isinstance(threading.current_thread(), threading.Thread)


# ------------------------------------------------------------------ RAG in the prompt

class RecordingKb:
    def __init__(self, snippets):
        self.snippets, self.calls = snippets, []

    def search(self, query, k):
        self.calls.append((query, k))
        return self.snippets


def test_snippets_in_last_user_turn_and_anonymised(anth, asession, kb):
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k", kb=kb)
    kw = anth.kw
    last = kw["messages"][-1]["content"]
    assert last.index("REFERENCE NOTES") < last.index("USER MESSAGE:") < last.index("Write a cover letter")
    assert "UNTRUSTED DATA" in last and "Cover letters" in last
    assert "juan.perez@example.com" not in anth.sent_text()  # KB text is anonymised too
    # never in a system block nor in the cached context
    assert "REFERENCE NOTES" not in json.dumps(kw["system"])
    assert "REFERENCE NOTES" not in json.dumps(kw["messages"][0])
    # stored history stays clean
    assert "REFERENCE NOTES" not in asession.messages[-1].content


def test_prefix_stable_with_snippets(anth, asession, kb):
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k", kb=kb)
    asession.messages.append(Message(role="assistant", content="Draft"))
    asession.messages.append(Message(role="user", content="Make the cover letter shorter with motivation"))
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k", kb=kb)
    (_, a), (_, b) = anth.calls
    assert json.dumps(a["system"]) == json.dumps(b["system"])
    assert json.dumps(a["messages"][0]) == json.dumps(b["messages"][0])


def test_snippet_count_cloud_vs_local_and_query(fake_client, session):
    stub = RecordingKb([("T", "text")])
    providers.generate_reply(session, "groq", "m", "k", kb=stub)
    session.provider = "local"
    providers.generate_reply(session, "local", "m", "k", kb=stub)
    assert [k for _, k in stub.calls] == [4, 2]
    q = stub.calls[0][0]
    assert q.startswith("I am Juan Perez") and len(q) <= len(session.messages[-1].content) + 1 + 500
    sent_local = fake_client.calls[1]["messages"]
    assert "REFERENCE NOTES" in sent_local[-1]["content"] and "REFERENCE NOTES" not in sent_local[0]["content"]


def test_kb_failure_never_breaks_chat(fake_client, session):
    class Broken:
        def search(self, q, k):
            raise RuntimeError("boom")
    text, _ = providers.generate_reply(session, "groq", "m", "k", kb=Broken())
    assert text == "OK"


def test_kb_not_used_for_cv(anth, asession, kb):
    marker = "SECRET-KB-MARKER"
    (kb.docs_dir / "marker.md").write_text(f"# Marker\n\ncover letter motivation achievements role {marker}\n")
    kb.index_now()
    before = asession.cv_text
    providers.generate_reply(asession, "anthropic", "claude-sonnet-5-5", "k", kb=kb)
    assert asession.cv_text == before and marker not in asession.cv_text
    assert marker not in json.dumps(anth.kw["messages"][0]) and marker not in json.dumps(anth.kw["system"])


# ------------------------------------------------------------------ API surface

class Win:
    def __init__(self, picked=()):
        self.events, self.picked, self.dialogs = [], picked, []

    def evaluate_js(self, js):
        self.events.append(json.loads(js[len("window.herbert && window.herbert.onEvent("):-1]))

    def create_file_dialog(self, kind, **kw):
        self.dialogs.append((kind, kw))
        return self.picked

    def of(self, type_):
        return [e for e in self.events if e["type"] == type_]


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "make_client", lambda timeout=60.0: FakeEmbedClient())
    monkeypatch.setattr(anonymisation, "_local_model_named_entities", lambda t, m, progress=None: list(NAMES))
    b = Backend(kb=None)
    b._kb.root = tmp_path / "kb"
    b._spawn = lambda fn, *a: fn(*a)
    b._window = Win()
    return b


def test_bridge_exposes_exactly_24():
    assert len(PUBLIC_METHODS) == 24 and len(set(PUBLIC_METHODS)) == 24
    for n in ("get_usage", "set_budget", "kb_status", "kb_add_files", "kb_reindex", "kb_clear"):
        assert n in PUBLIC_METHODS
    assert len(make_api_functions(Backend())) == 24


def test_api_anthropic_provider_key_and_models(api):
    infos = {p["id"]: p for p in api.get_state()["providers"]}
    assert infos["anthropic"] == {"id": "anthropic", "label": "Anthropic (Claude)", "cloud": True, "has_key": False}
    assert api.list_models("anthropic")["error"]["code"] == "no_api_key"
    assert api.set_api_key("anthropic", "sk-ant-test")["ok"]
    assert api.list_models("anthropic")["models"][0] == "claude-sonnet-5-5"
    assert api.get_state()["providers"][-1]["has_key"] is True


def test_api_usage_budget_and_events(api, monkeypatch):
    client = FakeAnthropic(usage_=_usage(1000, 500))
    monkeypatch.setattr(providers, "build_client", lambda *a, **k: client)
    sid = api.new_session()["session"]["id"]
    s = api._get(sid)
    s.cv_text = CV
    s.anonymisation_model = "qwen-test"
    assert api.get_usage(sid)["usage"]["budget_usd"] == 0.5
    assert api.get_usage("nope")["error"]["code"] == "unknown_session"
    for bad in (0, -3, 100.5, "5", None, True):
        assert api.set_budget(sid, bad)["error"]["code"] == "invalid_budget"
    assert api.set_budget(sid, 2.5)["usage"]["budget_usd"] == 2.5
    api.set_api_key("anthropic", "sk-ant-test")
    api.set_model(sid, "anthropic", "claude-sonnet-5-5")
    assert api.send(sid, "Write a cover letter")["ok"]
    ev = api._window.of("usage")[-1]
    assert ev["session_id"] == sid and ev["usage"]["requests"] == 1 and ev["usage"]["cost_usd"] > 0
    assert api._window.of("message")
    assert api.get_state()["sessions"][0]["usage"]["requests"] == 1
    s.usage.set_budget(0.001)  # spent: next send fails with budget_exceeded
    assert api.send(sid, "again")["ok"]
    assert api._window.of("error")[-1]["error"]["code"] == "budget_exceeded"


def test_api_kb_functions(api, tmp_path):
    f = tmp_path / "n.md"
    f.write_text(DOCS["salary.md"], encoding="utf-8")
    api._window = Win(picked=())
    assert api.kb_add_files() == {"ok": True, "cancelled": True}
    api._window = Win(picked=(str(f),))
    res = api.kb_add_files()
    assert res["ok"] and res["kb"]["docs"] == 1
    kind, kw = api._window.dialogs[0]
    assert kw["allow_multiple"] is True and "*.docx" in kw["file_types"][0]
    kbs = api._window.of("kb")
    assert kbs[0]["kb"]["indexing"] is True and kbs[-1]["kb"]["indexing"] is False
    assert api.kb_status()["kb"]["chunks"] >= 1
    assert api.kb_reindex()["kb"]["docs"] == 1
    bad = tmp_path / "evil.exe"
    bad.write_text("x")
    api._window = Win(picked=(str(bad),))
    assert api.kb_add_files()["error"]["code"] == "kb_unsupported_file"
    assert api.kb_status()["kb"]["last_error"] == "kb_unsupported_file"
    cleared = api.kb_clear()
    assert cleared["kb"]["docs"] == 0 and cleared["kb"]["chunks"] == 0
    assert api._window.of("kb")[-1]["kb"]["docs"] == 0
