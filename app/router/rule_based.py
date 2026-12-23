"""Simple, explainable rule-based intent router (baseline for Phase 5)."""

import re

from app.router.models import Intent, RouteResult

_SCAN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:scan|audit|semgrep|gitleaks|vulnerability|vulnerabilities|flaws?)\b", re.I),
    re.compile(r"\b(?:secret|secrets|leak|leaks|leaked|credentials?|hardcoded|exposed)\b", re.I),
    re.compile(r"\b(?:api key|aws key|private key|tokens?|password)\s*(?:committed|exposed|leaked)?", re.I),
    re.compile(r"\b(?:sql injection|command injection|xss|owasp|deserialization|pickle\.load|yaml\.load|eval|exec)\b", re.I),
    re.compile(r"\b(?:weak hash|md5|sha1|debug=true|shell=true|static analysis|security)\b", re.I),
    re.compile(r"\b(?:runtime\.exec|objectinputstream|subprocess|bad crypto|injection)\b", re.I),
)

_QUIZ_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:quiz|mcq|mcqs|multiple[- ]choice|flashcards?|exam|trivia)\b", re.I),
    re.compile(r"\b(?:test my|assess my|check my|drill me|challenge me|knowledge check)\b", re.I),
    re.compile(r"\b(?:practice (?:test|questions?)|interview questions?|viva|graded)\b", re.I),
    re.compile(r"\b(?:four (?:options|choices)|a/b/c/d)\b", re.I),
)

_ASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:how|what|where|why|which|when|explain|describe|walk me through|summarize|trace|list|show me|point me|outline)\b", re.I),
    re.compile(r"\b(?:function|method|class|module|repo|codebase|file|constant|exception|error|handler|config)\b", re.I),
    re.compile(r"\.[a-z]{1,4}\b|\(\)", re.I),
)

_UNSUPPORTED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:weather|poem|haiku|joke|recipe|flight|pizza|bitcoin|laptop|workout|alarm|netflix|spotify|birthday|translate|cover letter|lights|cricket)\b", re.I),
    re.compile(r"\b(?:book me|order a|send an email|delete all files|convert \d+)\b", re.I),
)


class RuleBasedRouter:
    """Keyword/regex intent classifier used as the interpretable Phase 5 baseline."""

    method = "rule"

    def route(self, text: str) -> RouteResult:
        counts: dict[Intent, int] = {
            "scan": sum(1 for p in _SCAN_PATTERNS if p.search(text)),
            "quiz": sum(1 for p in _QUIZ_PATTERNS if p.search(text)),
            "ask": sum(1 for p in _ASK_PATTERNS if p.search(text)),
            "unsupported": sum(1 for p in _UNSUPPORTED_PATTERNS if p.search(text)),
        }

        # Explicit task intents (scan/quiz/unsupported) take precedence over generic question words.
        if counts["unsupported"] > 0 and counts["scan"] == 0 and counts["quiz"] == 0:
            intent: Intent = "unsupported"
        elif counts["quiz"] > 0 and counts["quiz"] >= counts["scan"]:
            intent = "quiz"
        elif counts["scan"] > 0:
            intent = "scan"
        elif counts["ask"] > 0:
            intent = "ask"
        else:
            intent = "unsupported"

        total = sum(counts.values())
        if total == 0:
            scores = {k: (1.0 if k == intent else 0.0) for k in counts}
            confidence = 0.5
        else:
            scores = {k: round(v / total, 4) for k, v in counts.items()}
            confidence = round(min(1.0, max(0.55, counts[intent] / total + 0.25)), 4)

        return RouteResult(
            method="rule",
            intent=intent,
            confidence=confidence,
            scores=scores,
        )
