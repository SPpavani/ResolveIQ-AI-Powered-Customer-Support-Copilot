"""ResolveIQ CLI.   python main.py "I forgot my password"    |    python main.py -i"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from resolveiq import ResolveIQ, TfidfRetriever, load_articles
from resolveiq.llm import AnthropicLLM, ExtractiveLLM

KB = Path(__file__).parent / "data" / "kb"


def build(llm_name: str) -> ResolveIQ:
    if llm_name == "auto":
        llm_name = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "extractive"
    llm = AnthropicLLM() if llm_name == "anthropic" else ExtractiveLLM()
    return ResolveIQ(TfidfRetriever(load_articles(KB)), llm)


def show(res, as_json: bool) -> None:
    if as_json:
        print(json.dumps(res.to_dict(), indent=2))
        return
    print(f"\n[{res.action.upper()}] reason={res.reason} priority={res.priority} "
          f"score={res.top_score} coverage={res.coverage} {res.latency_ms}ms")
    if res.reply:
        print(f"\n{res.reply}\n")
    elif res.sources:
        print(f"Suggested articles for the agent: {', '.join(res.sources)}\n")


def main() -> None:
    p = argparse.ArgumentParser(description="ResolveIQ support-ticket copilot")
    p.add_argument("ticket", nargs="?", help="ticket text")
    p.add_argument("-i", "--interactive", action="store_true")
    p.add_argument("--llm", choices=["auto", "extractive", "anthropic"], default="auto")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    bot = build(a.llm)
    if a.ticket:
        show(bot.resolve(a.ticket), a.json)
    elif a.interactive:
        print(f"ResolveIQ ({bot.llm.name}). Type a ticket, or 'exit'.")
        while True:
            try:
                text = input("ticket> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text.lower() in {"exit", "quit"}:
                break
            if text:
                show(bot.resolve(text), a.json)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
