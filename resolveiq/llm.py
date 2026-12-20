"""Answer generators. ExtractiveLLM works offline; AnthropicLLM calls the Anthropic API."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

from .retriever import Article

ESCALATE_TOKEN = "ESCALATE"

SYSTEM_PROMPT = (
    "You are a customer-support assistant. Answer the customer's ticket using ONLY the knowledge-base "
    "articles provided. Be concise and friendly, give numbered steps when the article has them, and cite "
    "the article ids you used in square brackets, e.g. [password-reset]. If the articles do not clearly "
    f"answer the ticket, reply with exactly the single word {ESCALATE_TOKEN}. Never invent policies, "
    "prices or limits that are not in the articles."
)


@dataclass(frozen=True)
class Generation:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0


class LLM(Protocol):
    name: str

    def generate(self, ticket: str, articles: list[Article]) -> Generation: ...


class ExtractiveLLM:
    """Offline fallback: returns the opening lines of the best-matching article, with its citation."""

    name = "extractive"

    def __init__(self, max_lines: int = 7):
        self.max_lines = max_lines

    def generate(self, ticket: str, articles: list[Article]) -> Generation:
        if not articles:
            return Generation(ESCALATE_TOKEN)
        best = articles[0]
        lines = [ln.strip() for ln in best.body.splitlines() if ln.strip()]
        # Articles are written lead-first, so keep the opening lines in order; dropping a middle step
        # would produce instructions with gaps (1, 3, 4).
        text = "Hi, here is what our help centre says:\n\n" + "\n".join(lines[: self.max_lines])
        return Generation(f"{text}\n\n[{best.id}]")


class AnthropicLLM:
    """Generates a grounded reply with Claude. Needs `pip install anthropic` and ANTHROPIC_API_KEY."""

    name = "anthropic"

    def __init__(self, model: str | None = None, client=None, max_tokens: int = 500):
        self.model = model or os.getenv("RESOLVEIQ_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens
        if client is None:
            import anthropic  # imported lazily so offline mode needs no SDK

            client = anthropic.Anthropic()
        self.client = client

    def generate(self, ticket: str, articles: list[Article]) -> Generation:
        context = "\n\n".join(f"[{a.id}] {a.title}\n{a.body}" for a in articles)
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Knowledge base:\n{context}\n\nTicket:\n{ticket}"}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        return Generation(text, resp.usage.input_tokens, resp.usage.output_tokens)


def cited_ids(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\[([a-z0-9-]+)\]", text)))
