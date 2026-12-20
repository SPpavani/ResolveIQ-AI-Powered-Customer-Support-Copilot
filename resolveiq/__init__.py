"""ResolveIQ: a support-ticket copilot that decides between auto-reply and human escalation."""
from .copilot import Resolution, ResolveIQ
from .retriever import Article, Hit, TfidfRetriever, load_articles

__all__ = ["ResolveIQ", "Resolution", "TfidfRetriever", "Article", "Hit", "load_articles"]
