"""Orchestrates safe shallow clone -> Semgrep + Gitleaks -> PostgreSQL storage."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Callable
from uuid import UUID, uuid4

from psycopg_pool import ConnectionPool

from app.config import Settings
from app.ingestion.cloner import ClonedRepo, clone_repository
from app.scan.gitleaks import run_gitleaks
from app.scan.models import ScanExecutionResult
from app.scan.semgrep import run_semgrep
from app.security import redact_log_message

ClonerFn = Callable[..., AbstractContextManager[ClonedRepo]]
SemgrepRunnerFn = Callable[..., ScanExecutionResult]
GitleaksRunnerFn = Callable[..., ScanExecutionResult]


@dataclass(frozen=True)
class StoredScanSummary:
    scan_id: UUID
    repo_id: UUID
    commit_sha: str
    scanner: str
    scanner_version: str | None
    config_version: str
    status: str
    finding_count: int
    duration_ms: int
    error_message: str | None = None


_REPO_IGNORE_FILENAMES = {".semgrepignore", ".gitleaksignore"}


def prepare_scan_directory(repo_dir: Path, semgrep_ignore_source: Path) -> None:
    """Strip repo-supplied ignore files inside the temp clone and install RepoViva's .semgrepignore."""
    for current_dir, dirnames, filenames in os.walk(repo_dir, topdown=True, followlinks=False):
        if ".git" in dirnames:
            dirnames.remove(".git")
        current_path = Path(current_dir)
        for filename in filenames:
            if filename in _REPO_IGNORE_FILENAMES:
                target = current_path / filename
                try:
                    target.unlink()
                except OSError:
                    pass

    if semgrep_ignore_source.is_file():
        shutil.copyfile(semgrep_ignore_source, repo_dir / ".semgrepignore")


def scan_repository(
    repo_id: UUID,
    repo_url: str,
    target_commit_sha: str,
    settings: Settings,
    pool: ConnectionPool,
    cloner: ClonerFn = clone_repository,
    semgrep_runner: SemgrepRunnerFn = run_semgrep,
    gitleaks_runner: GitleaksRunnerFn = run_gitleaks,
) -> list[StoredScanSummary]:
    """Re-clone safely at the exact indexed commit SHA, run scanners with our configs, store facts."""
    results: list[tuple[str, ScanExecutionResult]] = []
    with cloner(repo_url, settings, target_commit_sha=target_commit_sha) as cloned:
        prepare_scan_directory(cloned.path, Path(settings.semgrep_ignore_path))
        commit_sha = cloned.commit_sha
        semgrep_res = semgrep_runner(
            repo_dir=cloned.path,
            config_path=Path(settings.semgrep_config_path),
            binary=settings.semgrep_bin,
            timeout_seconds=settings.scan_timeout_seconds,
        )
        gitleaks_res = gitleaks_runner(
            repo_dir=cloned.path,
            config_path=Path(settings.gitleaks_config_path),
            binary=settings.gitleaks_bin,
            timeout_seconds=settings.scan_timeout_seconds,
        )
        results.append((commit_sha, semgrep_res))
        results.append((commit_sha, gitleaks_res))

    summaries: list[StoredScanSummary] = []
    with pool.connection() as conn:
        with conn.cursor() as cur:
            for commit_sha, res in results:
                scan_id = uuid4()
                error_msg = redact_log_message(res.error_message) if res.error_message else None
                cur.execute(
                    """
                    INSERT INTO security_scans (
                        id, repo_id, commit_sha, scanner, scanner_version,
                        config_version, status, finding_count, duration_ms, error_message
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        scan_id,
                        repo_id,
                        commit_sha,
                        res.scanner,
                        res.scanner_version,
                        res.config_version,
                        res.status,
                        len(res.findings),
                        res.duration_ms,
                        error_msg,
                    ),
                )
                for finding in res.findings:
                    cur.execute(
                        """
                        INSERT INTO security_findings (
                            scan_id, repo_id, commit_sha, scanner, rule_id,
                            severity, file_path, start_line, end_line,
                            raw_message, snippet_masked
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        (
                            scan_id,
                            repo_id,
                            commit_sha,
                            finding.scanner,
                            finding.rule_id,
                            finding.severity,
                            finding.file_path,
                            finding.start_line,
                            finding.end_line,
                            finding.raw_message,
                            finding.snippet_masked,
                        ),
                    )
                summaries.append(
                    StoredScanSummary(
                        scan_id=scan_id,
                        repo_id=repo_id,
                        commit_sha=commit_sha,
                        scanner=res.scanner,
                        scanner_version=res.scanner_version,
                        config_version=res.config_version,
                        status=res.status,
                        finding_count=len(res.findings),
                        duration_ms=res.duration_ms,
                        error_message=error_msg,
                    )
                )
        conn.commit()
    return summaries
