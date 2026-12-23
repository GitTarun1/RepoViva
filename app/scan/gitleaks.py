"""Gitleaks CLI runner using RepoViva's own config only (never the repo's .gitleaks.toml)."""

import json
from pathlib import Path
import subprocess
import tempfile
import time

from app.scan.models import RawFinding, ScanExecutionResult
from app.security import REDACTED, mask_secrets, redact_log_message

GITLEAKS_CONFIG_VERSION = "repoviva-gitleaks-v1"


def _normalize_rel_path(raw_path: str, repo_dir: Path) -> str:
    try:
        return Path(raw_path).resolve().relative_to(repo_dir.resolve()).as_posix()
    except (OSError, ValueError):
        return raw_path.replace("\\", "/")


def _get_version(binary: str) -> str | None:
    try:
        res = subprocess.run(
            [binary, "version"],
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


def parse_gitleaks_json(raw_json: str, repo_dir: Path) -> list[RawFinding]:
    """Parse Gitleaks JSON report and ALWAYS redact matched secret values before storage."""
    if not raw_json.strip():
        return []
    data = json.loads(raw_json)
    if not isinstance(data, list):
        raise ValueError("Expected JSON list from Gitleaks report.")

    findings: list[RawFinding] = []
    for item in data:
        start_line = max(1, int(item.get("StartLine") or 1))
        end_line = max(start_line, int(item.get("EndLine") or start_line))
        rule_id = str(item.get("RuleID") or "unknown-secret")
        description = mask_secrets(str(item.get("Description") or f"Potential secret ({rule_id})"))
        secret_value = str(item.get("Secret") or "")
        match_text = str(item.get("Match") or "")
        # Redact the exact reported secret string AND run regex masking as defense in depth.
        if secret_value:
            match_text = match_text.replace(secret_value, REDACTED)
        snippet_masked = mask_secrets(match_text).strip()

        findings.append(
            RawFinding(
                scanner="gitleaks",
                rule_id=rule_id,
                severity="HIGH",
                file_path=_normalize_rel_path(str(item.get("File") or ""), repo_dir),
                start_line=start_line,
                end_line=end_line,
                raw_message=description,
                snippet_masked=snippet_masked,
            )
        )
    return findings


def run_gitleaks(
    repo_dir: Path,
    config_path: Path,
    binary: str = "gitleaks",
    timeout_seconds: int = 120,
) -> ScanExecutionResult:
    """Execute `gitleaks dir` with RepoViva's own TOML config and write report outside repo."""
    start = time.monotonic()
    resolved_config = config_path.resolve()
    if not resolved_config.is_file():
        return ScanExecutionResult(
            scanner="gitleaks",
            scanner_version=None,
            config_version=GITLEAKS_CONFIG_VERSION,
            status="failed",
            findings=[],
            duration_ms=int((time.monotonic() - start) * 1000),
            error_message=f"RepoViva Gitleaks config not found: {resolved_config}",
        )

    with tempfile.TemporaryDirectory(prefix="repoviva_gitleaks_") as report_dir:
        report_path = Path(report_dir) / "report.json"
        cmd = [
            binary,
            "dir",
            str(repo_dir),
            "--config",
            str(resolved_config),
            "--report-format",
            "json",
            "--report-path",
            str(report_path),
            "--exit-code",
            "0",
            "--ignore-gitleaks-allow",
            "--no-banner",
            "--no-color",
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
                scanner="gitleaks",
                scanner_version=None,
                config_version=GITLEAKS_CONFIG_VERSION,
                status="unavailable",
                findings=[],
                duration_ms=int((time.monotonic() - start) * 1000),
                error_message=f"'{binary}' binary is not installed or not on PATH.",
            )
        except subprocess.TimeoutExpired:
            return ScanExecutionResult(
                scanner="gitleaks",
                scanner_version=None,
                config_version=GITLEAKS_CONFIG_VERSION,
                status="failed",
                findings=[],
                duration_ms=int((time.monotonic() - start) * 1000),
                error_message=f"Gitleaks timed out after {timeout_seconds}s.",
            )

        duration_ms = int((time.monotonic() - start) * 1000)
        version = _get_version(binary)

        # Exit code 0 = ok, 1 = leaks found on older configs.
        if result.returncode not in (0, 1):
            return ScanExecutionResult(
                scanner="gitleaks",
                scanner_version=version,
                config_version=GITLEAKS_CONFIG_VERSION,
                status="failed",
                findings=[],
                duration_ms=duration_ms,
                error_message=redact_log_message(
                    result.stderr or result.stdout or f"Exit code {result.returncode}"
                ),
            )

        if not report_path.exists():
            return ScanExecutionResult(
                scanner="gitleaks",
                scanner_version=version,
                config_version=GITLEAKS_CONFIG_VERSION,
                status="completed",
                findings=[],
                duration_ms=duration_ms,
            )

        try:
            raw_json = report_path.read_text(encoding="utf-8", errors="replace")
            findings = parse_gitleaks_json(raw_json, repo_dir)
        except (OSError, ValueError, TypeError) as exc:
            return ScanExecutionResult(
                scanner="gitleaks",
                scanner_version=version,
                config_version=GITLEAKS_CONFIG_VERSION,
                status="failed",
                findings=[],
                duration_ms=duration_ms,
                error_message=f"Failed to parse Gitleaks JSON report: {redact_log_message(str(exc))}",
            )

    return ScanExecutionResult(
        scanner="gitleaks",
        scanner_version=version,
        config_version=GITLEAKS_CONFIG_VERSION,
        status="completed",
        findings=findings,
        duration_ms=duration_ms,
    )
