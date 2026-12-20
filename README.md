# ResolveIQ: AI-Powered Customer Support Copilot

ResolveIQ reads a support ticket and makes one decision: **answer it automatically with a cited reply, or escalate it to a human with suggested articles attached.** It is built around the trade-off support teams actually face: every wrongly automated reply costs trust, every needless escalation costs agent time, so the system is tuned to fail toward the human.

> All data is **synthetic**: a fictional product ("Acme Cloud"), 12 help-centre articles and hand-written tickets. Numbers below describe this repo's test sets, not production traffic.

## How a ticket flows

```
ticket
  │
  ▼
triage rules ── security / legal / payment dispute / data loss ──► ESCALATE (urgent/high)
  │ (always wins over retrieval)
  ▼
TF-IDF retrieval over the knowledge base (top 3 articles + confidence)
  │
  ▼
confidence gate: best-article score and ticket-word coverage ──► ESCALATE (low_confidence)
  │
  ▼
generator (Claude, or offline extractive fallback)
  │   - may answer ESCALATE itself                              ──► ESCALATE (llm_declined)
  ▼
grounding check: reply must cite a retrieved article            ──► ESCALATE (ungrounded_answer)
  │
  ▼
AUTO_REPLY with cited sources, latency and token usage
```

Every `Resolution` records the action, reason, priority, sources, scores, latency and tokens, so each decision is explainable and auditable.

## Results

Measured by `benchmark.py` with the offline generator (no API key needed):

| Metric | Dev set (25 tickets) | Blind hold-out (12 tickets) |
|---|---|---|
| Retrieval hit@1 / hit@3 | 100% / 100% | 100% / 100% |
| Deflection rate (auto-replied) | 76% | 58% |
| Correct deflection (right article cited) | 100% | 100% |
| **False deflection** (auto-replied but should escalate) | **0%** | **0%** |
| Missed deflection (escalated but answerable) | 0% | 12.5% (1 of 8) |
| Median latency | < 0.1 ms | < 0.1 ms |

How to read this honestly:

- The **dev set** was used to tune the confidence threshold (0.25), so its numbers are optimistic. Two real failures found there led to the synonym map and the coverage gate, not just a threshold change.
- The **hold-out set** was written afterwards and run once without tuning. Its one miss (`H07`, a webhook ticket scoring 0.20) escalated to a human, which is the safe direction.
- The score margin on the dev set is thin (highest wrong score 0.24, lowest right score 0.27). With 37 tickets this is a regression guard, not proof of production accuracy. A larger labelled set is the first roadmap item.
- Latency and tokens are near zero because the offline generator makes no model call. Run `python benchmark.py --llm anthropic` to measure real latency and token use with Claude.

## Run it

```bash
git clone https://github.com/SPpavani/ResolveIQ-AI-Powered-Customer-Support-Copilot.git
cd ResolveIQ-AI-Powered-Customer-Support-Copilot
pip install -r requirements-dev.txt

python main.py "I forgot my password, how do I reset it?"
python main.py "Someone logged into my account from another country"
python main.py -i                       # interactive
python main.py --json "How do I export my data?"
```

With no API key it runs fully offline using the extractive generator. To use Claude:

```bash
export ANTHROPIC_API_KEY="your-key"
export RESOLVEIQ_MODEL="claude-sonnet-5-5"   # optional, this is the default
python main.py --llm anthropic "How do I move from Pro to Business?"
python benchmark.py --llm anthropic
```

Tests and benchmark:

```bash
pytest -q                                          # 21 tests, offline
python benchmark.py                                # dev set
python benchmark.py --tickets holdout_tickets.json # blind hold-out set
```

## Project layout

| Path | Role |
|---|---|
| `resolveiq/triage.py` | Safety rules that force escalation regardless of retrieval |
| `resolveiq/retriever.py` | Dependency-free TF-IDF, synonym map, confidence and coverage scores |
| `resolveiq/llm.py` | `ExtractiveLLM` (offline) and `AnthropicLLM`, with a grounded-answer system prompt |
| `resolveiq/copilot.py` | The decision pipeline and the `Resolution` record |
| `benchmark.py` | Deflection, false-deflection, hit@k and latency metrics |
| `data/kb/` | 12 synthetic help-centre articles |
| `data/eval_tickets.json`, `data/holdout_tickets.json` | Labelled tickets |
| `tests/` | Offline tests using a fake LLM and a fake Anthropic client |
| `.github/workflows/ci.yml` | Runs tests and both benchmarks on Python 3.10 and 3.12 |

## Design decisions

- **Safety rules beat retrieval.** A security or legal ticket is escalated even when it matches an article perfectly.
- **Two-part confidence gate.** Cosine score alone let a feature request match the 2FA article because both contain the word "app". Coverage (how much of the ticket the article explains) makes that kind of coincidence visible.
- **Grounding check.** A reply that cites no retrieved article, or cites a made-up one, is rejected and escalated.
- **Escalations still help.** The human agent receives suggested articles and the reason for escalation.
- **Offline by default.** Tests and CI never need a key or network access, and the Claude path is exercised through an injected fake client.

## Known limitations

- Retrieval is lexical. A paraphrase with no shared vocabulary can be missed (hence the small synonym map).
- The knowledge base and tickets are synthetic and small.
- The Claude generator is unit-tested with a fake client; it has not been benchmarked live in this repo yet.
- English only. No conversation history: each ticket is handled independently.

## Roadmap

- [ ] Grow the labelled set to a few hundred tickets and report confidence intervals
- [ ] Hybrid retrieval (BM25 + embeddings) compared against TF-IDF on the same set
- [ ] Live Claude benchmark: latency, tokens and answer quality via an LLM judge
- [ ] FastAPI endpoint and a small web demo
- [ ] Feedback loop: log agent corrections and use them to recalibrate the threshold
