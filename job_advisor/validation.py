"""Post-generation validation (strict grounding), FAIL-CLOSED.

The validator extracts the draft's unbacked claims. If the LLM call fails or
its answer cannot be parsed, the result is status="failed" (export blocked) and
never "everything backed". The LLM call goes through providers.complete(), i.e.
through the single outbound privacy gate (cloud receives anonymised text only).
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata

from . import anonymisation, providers
from .prompts import build_validator_prompt
from .session import Message, Session, Validation, ValidationItem

# N-03: a sentence with less than half of its significant words in the CV +
# clarifications is ALWAYS flagged (deterministically, without the LLM).
UNBACKED_RATIO_THRESHOLD = 0.5

_STOPWORDS = frozenset({
    "a", "an", "and", "as", "at", "be", "been", "but", "by", "can", "do",
    "does", "for", "from", "has", "have", "he", "her", "his", "i", "in",
    "into", "is", "it", "its", "may", "me", "my", "of", "on",
    "or", "our", "over", "she", "so", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "under", "up", "was",
    "we", "were", "what", "when", "where", "which", "who", "with", "would",
    "year", "years", "y", "via", "each", "also", "only", "very", "must",
    "should", "all", "any", "some", "new", "old", "role", "job", "jobs",
})


def extract_claims(draft: str) -> list[str]:
    """Sentence-level claim extraction (deterministic)."""
    claims = []
    for sentence in re.split(r"[.!?;\n]+", draft):
        s = sentence.strip()
        if len(s) > 15:
            claims.append(s)
    return claims


# N-06: negations flip the meaning of a claim; they always count as significant
# words (even the 2-letter "no"), they are never stopwords.
_NEGATIONS = frozenset({
    "no", "not", "nunca", "sin", "never", "without", "ni", "jamas", "jam\u00e1s", "none", "nadie",
    "ningun", "ning\u00fan", "ninguno", "ninguna", "cannot", "neither", "nor",
})


def _significant_words(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    return {
        w for w in re.findall(r"[^\W_]{2,}", norm)
        if w in _NEGATIONS or (len(w) >= 3 and w not in _STOPWORDS)
    }


FIDELITY_THRESHOLD = 0.8
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(unicodedata.normalize("NFKC", text)))


SIMILARITY_THRESHOLD = 0.9
MIN_SIMILARITY_WORDS = 4
_MD_NOISE_RE = re.compile(r"[*_#`>|\u2022\u00b7~-]+")


def _norm_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).casefold()
    t = _MD_NOISE_RE.sub(" ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def _draft_segments(draft_text: str) -> set[str]:
    """Normalised lines, sentences and windows of up to 3 consecutive lines /
    4 consecutive sentences, plus whole blocks (blank-line separated)."""
    segs: set[str] = set()

    def windows(items: list[str], size: int) -> None:
        for n in range(1, size + 1):
            for k in range(0, len(items) - n + 1):
                segs.add(_norm_text(" ".join(items[k:k + n])))

    lines = [ln for ln in draft_text.splitlines() if ln.strip()]
    windows(lines, 3)
    sentences = [x for x in re.split(r"(?<=[.!?;])\s+|\n+", draft_text) if x.strip()]
    windows(sentences, 4)
    clauses = [x for x in re.split(r"[,;:()|–—]|\s-\s|[.!?]\s|\n", draft_text) if x.strip()]
    windows(clauses, 3)
    for block in re.split(r"\n\s*\n", draft_text):
        segs.add(_norm_text(block))
    segs.discard("")
    return segs


def _negs(norm: str) -> frozenset:
    return frozenset(w for w in norm.split() if w in _NEGATIONS)


def _best_similarity(text: str, segments: set[str]) -> float:
    target = _norm_text(text)
    target_negs = _negs(target)
    best = 0.0
    for seg in segments:
        if _negs(seg) != target_negs:  # a dropped/added negation flips the meaning
            continue
        sm = difflib.SequenceMatcher(None, target, seg, autojunk=False)
        bar = max(best, SIMILARITY_THRESHOLD)
        if sm.real_quick_ratio() < bar or sm.quick_ratio() < bar:
            continue
        best = max(best, sm.ratio())
        if best >= 1.0:
            break
    return best


def document_fidelity(strings: list[str], draft_text: str) -> bool:
    """True if every string of the exported document (a) has >=80% of its
    significant words in the approved draft (negations count), (b) only uses
    figures that exist in the draft and (c) for fields of >= 4 words, is
    >= 90% similar (difflib) to the best-matching line/sentence of the draft."""
    draft_words = _significant_words(draft_text)
    draft_numbers = _numbers(draft_text)
    segments: set[str] | None = None
    for text in strings:
        words = _significant_words(text)
        if words and len(words & draft_words) / len(words) < FIDELITY_THRESHOLD:
            return False
        # Every figure must exist in the draft ("5 years" must not become "15").
        if not _numbers(text) <= draft_numbers:
            return False
        if len(_norm_text(text).split()) >= MIN_SIMILARITY_WORDS:
            if segments is None:
                segments = _draft_segments(draft_text)
            if _best_similarity(text, segments) < SIMILARITY_THRESHOLD:
                return False
    return True


def programmatic_backing(claims: list[str], corpus: str) -> list[dict]:
    corpus_words = _significant_words(corpus)
    report = []
    for claim in claims:
        claim_words = _significant_words(claim)
        if not claim_words:
            continue
        overlap = len(claim_words & corpus_words) / len(claim_words)
        report.append({"claim": claim, "backed_ratio": round(overlap, 2), "source": "programmatic"})
    return report


def parse_verdicts(text: str, n_claims: int) -> list[int]:
    """Strict parse of {"verdicts":[{"i":1,"backed":true,"reason":"..."}]}.
    Returns the (1-based) indices judged NOT backed. Raises ValueError unless
    there is EXACTLY one verdict per claim index 1..n_claims (no missing,
    duplicated, extra or malformed verdicts)."""
    t = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, re.DOTALL)
    if fence:
        t = fence.group(1)
    data = json.loads(t)
    verdicts = data.get("verdicts") if isinstance(data, dict) else None
    if not isinstance(verdicts, list) or len(verdicts) != n_claims:
        raise ValueError("verdict count does not match the claims")
    seen: dict[int, bool] = {}
    for v in verdicts:
        if not isinstance(v, dict):
            raise ValueError("verdict is not an object")
        i, backed = v.get("i"), v.get("backed")
        if type(i) is not int or type(backed) is not bool:
            raise ValueError("malformed verdict")
        if i < 1 or i > n_claims or i in seen:
            raise ValueError("verdict index out of range or duplicated")
        seen[i] = backed
    return sorted(i for i, backed in seen.items() if not backed)


def user_clarifications(session: Session) -> str:
    return providers.snapshot(session).clarifications


def parse_llm_claims(text: str) -> list[str]:
    """Strict parse of the validator answer. Raises ValueError if unparseable."""
    t = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, re.DOTALL)
    if fence:
        t = fence.group(1)
    data = json.loads(t)  # ValueError on invalid JSON
    if isinstance(data, dict):
        for k in ("unbacked", "unbacked_claims", "claims"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
    if not isinstance(data, list) or not all(isinstance(c, str) for c in data):
        raise ValueError("validator answer is not a list of strings")
    return [c.strip() for c in data if c.strip()]


def validate_draft(
    session: Session, draft: Message, provider_id: str, model: str, api_key: str,
    token: int | None = None, progress=None,
) -> Validation:
    """Validate a draft. Never raises for LLM/parse failures: returns
    Validation(status="failed"). CV, history and token come from ONE snapshot.

    N-03: the claims (sentences of the text sent) are numbered LOCALLY and the
    model must return exactly one verdict per number; anything else is
    status="failed" (validation_failed). Claims shown to the user are the local
    sentences, never text written by the model.
    N-01: for cloud calls the draft's raw (placeholder) text is sent when valid
    for the current key epoch, never the restored one."""
    cloud = providers.PROVIDERS[provider_id].cloud
    ctx = providers.snapshot(session, token, cloud=cloud)
    items: list[ValidationItem] = []

    def _add(kind: str, text: str, source: str) -> None:
        items.append(ValidationItem(id=f"i{len(items) + 1}", kind=kind, text=text, source=source))

    # 6. Placeholders left unrestored in the draft.
    pending = list(draft.unmatched)
    for ph in anonymisation.find_placeholders(draft.content):
        if ph not in pending:
            pending.append(ph)
    for ph in pending:
        _add("placeholder", ph, "restore")

    # Deterministic check (local only).
    corpus = ctx.cv_text + chr(10) + ctx.clarifications
    seen: set[str] = set()
    for rep in programmatic_backing(extract_claims(draft.content), corpus):
        if rep["backed_ratio"] < UNBACKED_RATIO_THRESHOLD:
            _add("claim", rep["claim"], "programmatic")
            seen.add(rep["claim"].lower())

    # LLM pass through the outbound gate. Fail-closed.
    raw = providers.usable_raw(session, draft) if cloud else None
    send_text = raw if raw is not None else draft.content
    claims = extract_claims(send_text)
    unbacked: list[int] = []
    comp = None
    if not claims and send_text.strip():
        # Fail-closed: a non-empty draft that yields no judgeable claim (only
        # short fragments) must not pass as "ok" without the LLM check.
        return Validation(draft.id, "failed", items, "validation_failed")
    if claims:
        prompt = build_validator_prompt(send_text, ctx.cv_text, ctx.clarifications, claims=claims)
        try:
            comp = providers.complete(
                session, provider_id, model, api_key,
                [{"role": "user", "content": prompt}], ctx=ctx, task="validator",
                progress=progress,
            )
            unbacked = parse_verdicts(comp.text, len(claims))
        except (ValueError, TypeError):
            return Validation(draft.id, "failed", items, "validation_failed")
        except Exception as exc:  # provider / anonymisation failures
            code, _ = providers.classify_exception(exc)
            return Validation(draft.id, "failed", items, code)

    for i in unbacked:
        restored, _ = providers.restore_with(provider_id, claims[i - 1], comp.key)
        if restored.lower() not in seen:
            _add("claim", restored, "llm")
            seen.add(restored.lower())

    return Validation(draft.id, "unbacked" if items else "ok", items, None)
