"""Safe shallow Git cloning with strict limits and guaranteed temp cleanup."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
from typing import Iterator

from app.config import Settings
from app.security import (
    ParsedRepoURL,
    redact_log_message,
    validate_github_url,
    verify_github_repo_no_redirect,
)

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class CloneError(RuntimeError):
    """Raised when cloning a repository fails or times out."""


@dataclass(frozen=True)
class ClonedRepo:
    """Metadata for a safely cloned repository inside a temporary directory."""

    path: Path
    commit_sha: str
    parsed_url: ParsedRepoURL


def _safe_rmtree(path: Path) -> None:
    """Remove a directory tree on Windows/Linux even when Git creates read-only files."""
    if not path.exists():
        return

    def _handle_remove_readonly(func, target_path, _exc) -> None:
        os.chmod(target_path, stat.S_IWRITE | stat.S_IREAD)
        func(target_path)

    shutil.rmtree(path, onexc=_handle_remove_readonly)


def _git_env() -> dict[str, str]:
    """Build a hardened environment for Git subprocesses (no LFS smudge, no prompts)."""
    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = "echo"
    env["GCM_INTERACTIVE"] = "never"
    return env


def _read_commit_sha(repo_path: Path, timeout_seconds: int) -> str:
    """Read and validate the exact 40-char HEAD commit SHA."""
    result = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        env=_git_env(),
        check=False,
    )
    if result.returncode != 0:
        raise CloneError(
            f"Failed to read commit SHA: {redact_log_message(result.stderr or result.stdout)}"
        )
    sha = result.stdout.strip().lower()
    if not _SHA_RE.match(sha):
        raise CloneError(f"Unexpected commit SHA format: {sha!r}")
    return sha


@contextmanager
def clone_repository(
    raw_url: str,
    settings: Settings,
    verify_remote: bool = True,
) -> Iterator[ClonedRepo]:
    """Validate, shallow-clone without submodules/LFS/symlinks, and always delete temp files."""
    parsed_url = validate_github_url(raw_url)
    if verify_remote:
        verify_github_repo_no_redirect(parsed_url, timeout_seconds=10.0)

    temp_root = Path(tempfile.mkdtemp(prefix="repoviva_"))
    repo_dir = temp_root / "repo"
    try:
        cmd = [
            "git",
            "-c",
            "core.symlinks=false",
            "-c",
            "http.followRedirects=false",
            "-c",
            "protocol.file.allow=never",
            "-c",
            "submodule.recurse=false",
            "clone",
            "--depth",
            "1",
            "--single-branch",
            "--no-tags",
            "--no-recurse-submodules",
            "--",
            parsed_url.clone_url,
            str(repo_dir),
        ]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=settings.clone_timeout_seconds,
                env=_git_env(),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CloneError(
                f"Clone timed out after {settings.clone_timeout_seconds}s."
            ) from exc
        except OSError as exc:
            raise CloneError(f"Could not execute git clone: {redact_log_message(str(exc))}") from exc

        if result.returncode != 0:
            raise CloneError(
                f"git clone failed: {redact_log_message(result.stderr or result.stdout)}"
            )

        commit_sha = _read_commit_sha(repo_dir, timeout_seconds=10)
        yield ClonedRepo(
            path=repo_dir,
            commit_sha=commit_sha,
            parsed_url=parsed_url,
        )
    finally:
        _safe_rmtree(temp_root)
