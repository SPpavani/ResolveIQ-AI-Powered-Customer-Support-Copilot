"""Dependency-free TF-IDF retrieval over a folder of markdown knowledge-base articles."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the and or but if then of to in on at for from by with without is are was were be been "
    "do does did can could should would will my our your their it its this that these those i we you "
    "me us they he she how what when where why which who please help need want get got have has had "
    "not no yes so as about into out up down over under again also just very".split()
)


def _stem(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


# Small domain synonym map: customers rarely use the exact words of the help-centre article.
SYNONYMS = {
    "colleague": "member", "coworker": "member", "teammate": "member", "employee": "member",
    "quota": "storage", "space": "storage", "signon": "sso", "okta": "sso", "saml": "sso",
    "login": "sign", "log": "sign", "locked": "lost",
}


def tokenize(text: str) -> list[str]:
    toks = [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
    return [SYNONYMS.get(t, t) for t in toks]


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    body: str


@dataclass(frozen=True)
class Hit:
    article: Article
    score: float
    coverage: float = 0.0   # idf-weighted share of the ticket's content words found in this article


def load_articles(kb_dir: str | Path) -> list[Article]:
    """Load every .md file; the first '# ' line is the title and the file stem is the id."""
    articles = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        body = "\n".join(lines[1:]).strip()
        articles.append(Article(path.stem, title, body))
    if not articles:
        raise FileNotFoundError(f"No .md articles found in {kb_dir}")
    return articles


class TfidfRetriever:
    """Cosine similarity over TF-IDF vectors. Title tokens count double."""

    def __init__(self, articles: list[Article]):
        self.articles = articles
        docs = [tokenize(a.title) * 2 + tokenize(a.body) for a in articles]
        n = len(docs)
        df = Counter(t for d in docs for t in set(d))
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self._unseen_idf = math.log(1 + n) + 1.0      # words absent from the whole KB are maximally informative
        self._doc_terms = [set(d) for d in docs]
        self._vecs = [self._vectorise(d) for d in docs]

    def _vectorise(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(t for t in tokens if t in self._idf)
        vec = {t: (1 + math.log(c)) * self._idf[t] for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {t: v / norm for t, v in vec.items()} if norm else {}

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = self._vectorise(tokenize(query))
        if not q:
            return []
        words = set(tokenize(query))
        total = sum(self._idf.get(t, self._unseen_idf) for t in words)
        scored = [
            Hit(a, sum(w * v.get(t, 0.0) for t, w in q.items()),
                sum(self._idf.get(t, self._unseen_idf) for t in words & terms) / total)
            for a, v, terms in zip(self.articles, self._vecs, self._doc_terms)
        ]
        scored = [h for h in scored if h.score > 0]
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]
