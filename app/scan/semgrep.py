"""Semgrep CLI runner using RepoViva's own ruleset only (never the repo's config)."""

import json
from pathlib import Path
import re
import subprocess
import time

from app.scan.models import RawFinding, ScanExecutionResult
from app.security import REDACTED, is_safe_relative_path, mask_secrets, redact_log_message

SEMGREP_CONFIG_VERSION = "repoviva-semgrep-v1"
_REQUIRES_LOGIN_MARKER = "requires login"
_PRIVATE_KEY_BLOCK_RE = re.compile(
    r"(-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)(.*?)(-----END [A-Z0-9 ]*PRIVATE KEY-----)",
    re.DOTALL,
)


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


def _mask_private_key_blocks_preserve_lines(full_text: str) -> str:
    """Replace lines inside PEM private key blocks with [REDACTED] without shifting line numbers."""

    def _replace(match: re.Match[str]) -> str:
        header, body, footer = match.group(1), match.group(2), match.group(3)
        masked_body = re.sub(r"[^\r\n]+", REDACTED, body)
        return f"{header}{masked_body}{footer}"

    return _PRIVATE_KEY_BLOCK_RE.sub(_replace, full_text)


def _read_masked_snippet(
    raw_path: str,
    repo_dir: Path,
    start_line: int,
    end_line: int,
    file_cache: dict[str, list[str] | None],
) -> str:
    """Safely read start_line..end_line from cloned repo after whole-file key-block masking."""
    rel = _normalize_rel_path(raw_path, repo_dir)
    if rel not in file_cache:
        candidate = (repo_dir / rel)
        if not candidate.is_file() or not is_safe_relative_path(repo_dir, candidate):
            file_cache[rel] = None
        else:
            try:
                raw_text = candidate.read_text(encoding="utf-8", errors="replace")
                masked_text = _mask_private_key_blocks_preserve_lines(raw_text)
                file_cache[rel] = masked_text.splitlines()
            except OSError:
                file_cache[rel] = None

    lines = file_cache[rel]
    if not lines:
        return ""
    lo = max(1, start_line)
    hi = min(len(lines), max(lo, end_line))
    if lo > len(lines):
        return ""
    sliced = "\n".join(lines[lo - 1 : hi])
    return mask_secrets(sliced).strip()


def parse_semgrep_json(raw_json: str, repo_dir: Path) -> list[RawFinding]:
    """Parse Semgrep JSON output into masked deterministic RawFinding objects."""
    data = json.loads(raw_json)
    findings: list[RawFinding] = []
    file_cache: dict[str, list[str] | None] = {}
    for item in data.get("results", []):
        extra = item.get("extra") or {}
        start = item.get("start") or {}
        end = item.get("end") or {}
        start_line = max(1, int(start.get("line") or 1))
        end_line = max(start_line, int(end.get("line") or start_line))
        raw_path = str(item.get("path") or "")
        message = mask_secrets(str(extra.get("message") or item.get("check_id") or "Finding"))

        raw_lines = str(extra.get("lines") or "").strip()
        if not raw_lines or raw_lines.lower() == _REQUIRES_LOGIN_MARKER:
            snippet = _read_masked_snippet(raw_path, repo_dir, start_line, end_line, file_cache)
        else:
            snippet = mask_secrets(raw_lines).strip()

        findings.append(
            RawFinding(
                scanner="semgrep",
                rule_id=str(item.get("check_id") or "unknown-rule"),
                severity=str(extra.get("severity") or "WARNING").upper(),
                file_path=_normalize_rel_path(raw_path, repo_dir),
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
