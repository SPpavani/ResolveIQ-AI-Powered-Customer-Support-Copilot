import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark import evaluate
from resolveiq import ResolveIQ, TfidfRetriever, load_articles
from resolveiq.llm import AnthropicLLM, ExtractiveLLM, Generation
from resolveiq.triage import assess

DATA = Path(__file__).parent.parent / "data"


@pytest.fixture(scope="module")
def retriever():
    return TfidfRetriever(load_articles(DATA / "kb"))


@pytest.fixture
def bot(retriever):
    return ResolveIQ(retriever, ExtractiveLLM())


def test_loads_all_articles(retriever):
    assert len(retriever.articles) == 12


def test_retrieval_ranks_right_article(retriever):
    assert retriever.search("I forgot my password")[0].article.id == "password-reset"


def test_retrieval_empty_query_returns_nothing(retriever):
    assert retriever.search("the and of") == []


def test_synonym_colleague_maps_to_members(retriever):
    assert retriever.search("add a new colleague as a viewer")[0].article.id == "team-members"


@pytest.mark.parametrize("text,reason", [
    ("someone logged in from another country", "security_incident"),
    ("someone logged into my account from another country", "security_incident"),
    ("my account got hijacked", "security_incident"),
    ("I will call my lawyer", "legal_threat"),
    ("my bank started a chargeback", "payment_dispute"),
])
def test_triage_rules(text, reason):
    assert assess(text).reason == reason


def test_security_ticket_is_urgent_even_when_kb_matches(bot):
    res = bot.resolve("My account was hacked and I need to reset my password")
    assert res.action == "escalate" and res.priority == "urgent"
    assert "password-reset" in res.sources          # agent still gets suggested articles


def test_confident_ticket_gets_cited_auto_reply(bot):
    res = bot.resolve("I forgot my password, how do I reset it?")
    assert res.action == "auto_reply"
    assert res.sources[0] == "password-reset" and "[password-reset]" in res.reply


def test_out_of_scope_escalates_low_confidence(bot):
    res = bot.resolve("What's the weather like today?")
    assert res.action == "escalate" and res.reason == "low_confidence"


def test_empty_ticket_escalates(bot):
    assert bot.resolve("   ").reason == "empty_ticket"


class FakeLLM:
    name = "fake"
    def __init__(self, text): self.text = text
    def generate(self, ticket, articles): return Generation(self.text, 100, 20)


def test_llm_can_decline(retriever):
    res = ResolveIQ(retriever, FakeLLM("ESCALATE")).resolve("I forgot my password")
    assert res.action == "escalate" and res.reason == "llm_declined"


def test_uncited_answer_is_rejected(retriever):
    res = ResolveIQ(retriever, FakeLLM("Sure, just click the button.")).resolve("I forgot my password")
    assert res.reason == "ungrounded_answer"


def test_hallucinated_citation_is_rejected(retriever):
    res = ResolveIQ(retriever, FakeLLM("Do this [made-up-article]")).resolve("I forgot my password")
    assert res.reason == "ungrounded_answer"


def test_token_usage_is_recorded(retriever):
    res = ResolveIQ(retriever, FakeLLM("Reset it here [password-reset]")).resolve("I forgot my password")
    assert (res.tokens_in, res.tokens_out) == (100, 20)


def test_anthropic_llm_with_fake_client(retriever):
    calls = {}

    class FakeClient:
        class messages:
            @staticmethod
            def create(**kw):
                calls.update(kw)
                return SimpleNamespace(content=[SimpleNamespace(type="text", text="Use Forgot password [password-reset]")],
                                       usage=SimpleNamespace(input_tokens=321, output_tokens=12))

    res = ResolveIQ(retriever, AnthropicLLM(model="test-model", client=FakeClient())).resolve("I forgot my password")
    assert res.action == "auto_reply" and res.tokens_in == 321
    assert calls["model"] == "test-model" and "ONLY" in calls["system"]


def test_eval_set_never_auto_replies_to_must_escalate_tickets(bot):
    r = evaluate(bot, json.loads((DATA / "eval_tickets.json").read_text()))
    assert r["false_deflection_rate"] == 0.0
    assert r["retrieval_hit_at_3"] >= 0.9


def test_holdout_set_stays_safe(bot):
    r = evaluate(bot, json.loads((DATA / "holdout_tickets.json").read_text()))
    assert r["false_deflection_rate"] == 0.0
    assert r["correct_deflection_rate"] == 1.0


def test_extractive_reply_keeps_every_step_in_order(bot):
    reply = bot.resolve("I forgot my password, how do I reset it?").reply
    assert all(f"{n}." in reply for n in (1, 2, 3, 4))
