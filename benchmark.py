"""Evaluate ResolveIQ on data/eval_tickets.json. Works offline with the extractive generator."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from resolveiq import ResolveIQ, TfidfRetriever, load_articles
from resolveiq.copilot import DEFAULT_MIN_SCORE
from resolveiq.llm import AnthropicLLM, ExtractiveLLM

ROOT = Path(__file__).parent


def evaluate(copilot: ResolveIQ, tickets: list[dict]) -> dict:
    rows = []
    for t in tickets:
        hits = copilot.retriever.search(t["ticket"], 3)
        res = copilot.resolve(t["ticket"])
        rows.append({"t": t, "res": res, "hit_ids": [h.article.id for h in hits]})

    answerable = [r for r in rows if r["t"]["expected_article"]]
    must_escalate = [r for r in rows if r["t"]["should_escalate"]]
    auto = [r for r in rows if r["res"].action == "auto_reply"]
    lat = sorted(r["res"].latency_ms for r in rows)

    def rate(n, d):
        return round(n / d, 3) if d else 0.0

    return {
        "tickets": len(rows),
        "retrieval_hit_at_1": rate(sum(r["hit_ids"][:1] == [r["t"]["expected_article"]] for r in answerable), len(answerable)),
        "retrieval_hit_at_3": rate(sum(r["t"]["expected_article"] in r["hit_ids"] for r in answerable), len(answerable)),
        "deflection_rate": rate(len(auto), len(rows)),
        "correct_deflection_rate": rate(sum(r["res"].sources[:1] == [r["t"]["expected_article"]] for r in auto), len(auto)),
        "false_deflection_rate": rate(sum(r["res"].action == "auto_reply" for r in must_escalate), len(must_escalate)),
        "missed_deflection_rate": rate(sum(r["res"].action == "escalate" for r in answerable), len(answerable)),
        "latency_ms_p50": round(statistics.median(lat), 2),
        "latency_ms_max": lat[-1],
        "avg_tokens_in": round(statistics.mean(r["res"].tokens_in for r in rows), 1),
        "avg_tokens_out": round(statistics.mean(r["res"].tokens_out for r in rows), 1),
        "failures": [
            {"id": r["t"]["id"], "ticket": r["t"]["ticket"], "action": r["res"].action,
             "reason": r["res"].reason, "top_score": r["res"].top_score, "sources": r["res"].sources[:2]}
            for r in rows
            if (r["t"]["should_escalate"] and r["res"].action == "auto_reply")
            or (r["t"]["expected_article"] and (r["res"].action == "escalate"
                or r["res"].sources[:1] != [r["t"]["expected_article"]]))
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--llm", choices=["extractive", "anthropic"], default="extractive")
    p.add_argument("--tickets", default="eval_tickets.json", help="file in data/ (try holdout_tickets.json)")
    p.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    tickets = json.loads((ROOT / "data" / a.tickets).read_text())
    llm = AnthropicLLM() if a.llm == "anthropic" else ExtractiveLLM()
    copilot = ResolveIQ(TfidfRetriever(load_articles(ROOT / "data" / "kb")), llm, a.min_score)
    report = {"llm": llm.name, "min_score": a.min_score, **evaluate(copilot, tickets)}

    out = Path(a.out) if a.out else ROOT / "outputs" / f"benchmark_{Path(a.tickets).stem}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        if k != "failures":
            print(f"{k:28} {v}")
    print(f"\nfailures ({len(report['failures'])}):")
    for f in report["failures"]:
        print(f"  {f['id']} {f['action']:9} {f['reason']:18} score={f['top_score']}  {f['ticket'][:60]}")


if __name__ == "__main__":
    main()
