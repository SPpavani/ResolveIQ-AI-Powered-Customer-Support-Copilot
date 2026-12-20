"""The ResolveIQ decision pipeline: triage -> retrieve -> confidence gate -> generate -> verify."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .llm import ESCALATE_TOKEN, LLM, cited_ids
from .retriever import TfidfRetriever
from .triage import assess

DEFAULT_MIN_SCORE = 0.25      # cosine similarity of the best article
DEFAULT_MIN_COVERAGE = 0.20   # share of the ticket's content words the best article covers


@dataclass
class Resolution:
    ticket: str
    action: str                 # "auto_reply" or "escalate"
    reason: str
    priority: str = "normal"
    reply: str | None = None
    sources: list[str] = field(default_factory=list)       # articles used (auto) or suggested (escalate)
    top_score: float = 0.0
    coverage: float = 0.0
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class ResolveIQ:
    def __init__(self, retriever: TfidfRetriever, llm: LLM, min_score: float = DEFAULT_MIN_SCORE,
                 min_coverage: float = DEFAULT_MIN_COVERAGE, top_k: int = 3):
        self.retriever, self.llm, self.top_k = retriever, llm, top_k
        self.min_score, self.min_coverage = min_score, min_coverage

    def resolve(self, ticket: str) -> Resolution:
        start = time.perf_counter()
        ticket = ticket.strip()
        hits = self.retriever.search(ticket, self.top_k) if ticket else []
        top = hits[0].score if hits else 0.0
        cov = hits[0].coverage if hits else 0.0
        ids = [h.article.id for h in hits]
        suggest = [h.article.id for h in hits if h.score >= self.min_score * 0.6]   # skip noise for the agent

        def done(**kw) -> Resolution:
            kw.setdefault("sources", suggest)
            return Resolution(ticket=ticket, top_score=round(top, 4), coverage=round(cov, 4),
                              latency_ms=round((time.perf_counter() - start) * 1000, 2), **kw)

        if not ticket:
            return done(action="escalate", reason="empty_ticket", sources=[])

        triage = assess(ticket)
        if triage.escalate:                       # safety rules beat retrieval confidence
            return done(action="escalate", reason=triage.reason, priority=triage.priority)

        if top < self.min_score or cov < self.min_coverage:   # not confident enough to answer unattended
            return done(action="escalate", reason="low_confidence")

        gen = self.llm.generate(ticket, [h.article for h in hits])
        text = gen.text.strip()
        tokens = {"tokens_in": gen.tokens_in, "tokens_out": gen.tokens_out}
        if text.upper().startswith(ESCALATE_TOKEN):
            return done(action="escalate", reason="llm_declined", **tokens)

        cited = [c for c in cited_ids(text) if c in ids]
        if not cited:                             # an answer that cites nothing is not grounded
            return done(action="escalate", reason="ungrounded_answer", **tokens)

        return done(action="auto_reply", reason="confident_grounded_answer", reply=text,
                    sources=cited + [i for i in ids if i not in cited], **tokens)
