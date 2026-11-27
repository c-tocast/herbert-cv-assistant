"""Pure-Python BM25 with accent-folded lowercase tokens and ES+EN stopwords."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_STOP_ES = (
    "a al algo ante como con contra cual cuando de del desde donde el ella ellos en entre era es esa ese eso esta "
    "estas este esto estos fue ha han hasta hay la las le les lo los mas me mi mis muy no nos o otra otro para pero "
    "por porque que se ser si sin sobre su sus te tu tus un una uno unos y ya"
)
_STOP_EN = (
    "a about after all also am an and any are as at be been but by can could did do does for from had has have he her "
    "his how i if in into is it its just me my no not of on or our out she so than that the their them then there "
    "these they this to up us was we were what when where which who will with would you your"
)


def fold(text: str) -> str:
    """NFKC + casefold + accents removed (combining marks dropped)."""
    nfd = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text or "").casefold())
    return unicodedata.normalize("NFC", "".join(c for c in nfd if not unicodedata.combining(c)))


STOPWORDS = frozenset(fold(w) for w in (_STOP_ES + " " + _STOP_EN).split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(fold(text)) if t not in STOPWORDS and len(t) > 1]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avgdl = (sum(self.lens) / self.n) if self.n else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = [0.0] * self.n
        terms = set(query_tokens)
        for i, tf in enumerate(self.tfs):
            dl = self.lens[i]
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl else self.k1
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out

    def search(self, query_tokens: list[str], top_n: int = 20) -> list[tuple[int, float]]:
        """[(doc index, score)] best first, score > 0 only."""
        ranked = sorted(
            ((i, s) for i, s in enumerate(self.scores(query_tokens)) if s > 0),
            key=lambda x: (-x[1], x[0]),
        )
        return ranked[:top_n]
