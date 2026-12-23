"""Data models keeping deterministic scanner facts strictly separate from LLM text."""

from dataclasses import dataclass
from typing import Literal

ScannerName = Literal["semgrep", "gitleaks"]
ScanStatus = Literal["completed", "failed", "unavailable"]


@dataclass(frozen=True)
class RawFinding:
    """Deterministic fact emitted by Semgrep or Gitleaks (already secret-masked)."""

    scanner: ScannerName
    rule_id: str
    severity: str
    file_path: str
    start_line: int
    end_line: int
    raw_message: str
    snippet_masked: str


@dataclass(frozen=True)
class ScanExecutionResult:
    """Result from running one scanner binary against a repository directory."""

    scanner: ScannerName
    scanner_version: str | None
    config_version: str
    status: ScanStatus
    findings: list[RawFinding]
    duration_ms: int
    error_message: str | None = None
