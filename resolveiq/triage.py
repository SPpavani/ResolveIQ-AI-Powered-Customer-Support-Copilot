"""Rule-based safety triage. These tickets always go to a human, whatever retrieval says."""
from __future__ import annotations

import re
from dataclasses import dataclass

_RULES: list[tuple[str, str, re.Pattern]] = [
    ("urgent", "security_incident",
     re.compile(r"\b(hack(ed)?|hijack(ed)?|breach(ed)?|compromis\w*|unauthori[sz]ed|stolen|taken over|"
                r"someone\s+(logged|signed)\s+in(to)?|someone\s+(accessed|got into))\b", re.I)),
    ("high", "legal_threat",
     re.compile(r"\b(lawyer|attorney|lawsuit|sue|legal action|gdpr|subpoena)\b", re.I)),
    ("high", "payment_dispute",
     re.compile(r"\b(chargeback|dispute[ds]?|fraud\w*)\b", re.I)),
    ("high", "data_loss",
     re.compile(r"\b(deleted (our|my) (production )?data|lost (all )?(our|my) data|data loss)\b", re.I)),
]


@dataclass(frozen=True)
class Triage:
    escalate: bool
    priority: str = "normal"
    reason: str = ""


def assess(ticket: str) -> Triage:
    for priority, reason, pattern in _RULES:
        if pattern.search(ticket):
            return Triage(True, priority, reason)
    return Triage(False)
