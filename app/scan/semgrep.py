"""Semgrep CLI runner using RepoViva's own ruleset only (never the repo's config)."""

import json
from pathlib import Path
import subprocess
import time

from app.scan.models import RawFinding, ScanExecutionResult
from app.security import mask_secrets, redact_log_message

SEMGREP_CONFIG_VERSION = "repoviva-semgrep-v1"


def _normalize_rel_path(raw_path: str, repo_dir: Path) -> str:
    try:
        return Path(raw_path).resolve().relative_to(repo_dir.resolve()).as_posix()
    except (OSError, ValueError):
        return raw_path.replace("\\", "/")


def _get_version(binary: str) -> str | None:
    try:
        res = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def parse_semgrep_json(raw_json: str, repo_dir: Path) -> list[RawFinding]:
    """Parse Semgrep JSON output into masked deterministic RawFinding objects."""
    data = json.loads(raw_json)
    findings: list[RawFinding] = []
    for item in data.get("results", []):
        extra = item.get("extra") or {}
        start = item.get("start") or {}
        end = item.get("end") or {}
        start_line = max(1, int(start.get("line") or 1))
        end_line = max(start_line, int(end.get("line") or start_line))
        message = mask_secrets(str(extra.get("message") or item.get("check_id") or "Finding"))
        snippet = mask_secrets(str(extra.get("lines") or "")).strip()
        findings.append(
            RawFinding(
                scanner="semgrep",
                rule_id=str(item.get("check_id") or "unknown-rule"),
                severity=str(extra.get("severity") or "WARNING").upper(),
                file_path=_normalize_rel_path(str(item.get("path") or ""), repo_dir),
                start_line=start_line,
                end_line=end_line,
                raw_message=message,
                snippet_masked=snippet,
            )
        )
    return findings


def run_semgrep(
    repo_dir: Path,
    config_path: Path,
    binary: str = "semgrep",
    timeout_seconds: int = 120,
) -> ScanExecutionResult:
    """Execute Semgrep with RepoViva's own config, disabling # nosem and metrics."""
    start = time.monotonic()
    resolved_config = config_path.resolve()
    if not resolved_config.is_file():
        return ScanExecutionResult(
            scanner="semgrep",
            scanner_version=None,
            config_version=SEMGREP_CONFIG_VERSION,
            status="failed",
            findings=[],
            duration_ms=int((time.monotonic() - start) * 1000),
            error_message=f"RepoViva Semgrep config not found: {resolved_config}",
        )

    cmd = [
        binary,
        "scan",
        "--config",
        str(resolved_config),
        "--json",
        "--metrics=off",
        "--disable-nosem",
        "--no-git-ignore",
        "--quiet",
        str(repo_dir),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except FileNotFoundError:
        return ScanExecutionResult(
            scanner="semgrep",
            scanner_version=None,
            config_version=SEMGREP_CONFIG_VERSION,
            status="unavailable",
            findings=[],
            duration_ms=int((time.monotonic() - start) * 1000),
            error_message=f"'{binary}' binary is not installed or not on PATH.",
        )
    except subprocess.TimeoutExpired:
        return ScanExecutionResult(
            scanner="semgrep",
            scanner_version=None,
            config_version=SEMGREP_CONFIG_VERSION,
            status="failed",
            findings=[],
            duration_ms=int((time.monotonic() - start) * 1000),
            error_message=f"Semgrep timed out after {timeout_seconds}s.",
        )

    duration_ms = int((time.monotonic() - start) * 1000)
    version = _get_version(binary)

    if result.returncode not in (0, 1):
        return ScanExecutionResult(
            scanner="semgrep",
            scanner_version=version,
            config_version=SEMGREP_CONFIG_VERSION,
            status="failed",
            findings=[],
            duration_ms=duration_ms,
            error_message=redact_log_message(result.stderr or result.stdout or f"Exit code {result.returncode}"),
        )

    try:
        findings = parse_semgrep_json(result.stdout, repo_dir)
    except (ValueError, TypeError) as exc:
        return ScanExecutionResult(
            scanner="semgrep",
            scanner_version=version,
            config_version=SEMGREP_CONFIG_VERSION,
            status="failed",
            findings=[],
            duration_ms=duration_ms,
            error_message=f"Failed to parse Semgrep JSON output: {redact_log_message(str(exc))}",
        )

    return ScanExecutionResult(
        scanner="semgrep",
        scanner_version=version,
        config_version=SEMGREP_CONFIG_VERSION,
        status="completed",
        findings=findings,
        duration_ms=duration_ms,
    )
