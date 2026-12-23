"""Safe shallow Git cloning with live size/time limits, exact-commit fetch, and cleanup."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time
from typing import Iterator

from app.config import Settings
from app.ingestion.filters import RepoLimitError
from app.security import (
    ParsedRepoURL,
    redact_log_message,
    validate_github_url,
    verify_github_repo_no_redirect,
)

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_CLONE_POLL_INTERVAL_SECONDS = 0.1


class CloneError(RuntimeError):
    """Raised when cloning or fetching a repository commit fails or times out."""


@dataclass(frozen=True)
class ClonedRepo:
    """Metadata for a safely cloned repository inside a temporary directory."""

    path: Path
    commit_sha: str
    parsed_url: ParsedRepoURL
    symlink_paths: frozenset[str] = frozenset()


def list_git_symlink_paths(repo_path: Path, timeout_seconds: int = 15) -> frozenset[str]:
    """Return repo-relative POSIX paths recorded as Git symlinks (mode 120000).

    Needed because cloning with core.symlinks=false checks symlinks out as plain text files,
    so filesystem Path.is_symlink() alone will miss them.
    """
    result = subprocess.run(
        ["git", "-C", str(repo_path), "ls-files", "-s", "-z"],
        capture_output=True,
        timeout=timeout_seconds,
        env=_git_env(),
        check=False,
    )
    if result.returncode != 0:
        raise CloneError(
            f"Failed to list git index entries: "
            f"{redact_log_message(result.stderr.decode('utf-8', errors='replace'))}"
        )

    symlinks: set[str] = set()
    for entry in result.stdout.split(b"\x00"):
        if not entry:
            continue
        meta, sep, raw_path = entry.partition(b"\t")
        if not sep:
            continue
        parts = meta.split(b" ")
        if parts and parts[0] == b"120000":
            symlinks.add(raw_path.decode("utf-8", errors="surrogateescape").replace("\\", "/"))
    return frozenset(symlinks)


def _safe_rmtree(path: Path) -> None:
    """Remove a directory tree on Windows/Linux even when Git creates read-only files."""
    if not path.exists():
        return

    def _handle_remove_readonly(func, target_path, _exc) -> None:
        os.chmod(target_path, stat.S_IWRITE | stat.S_IREAD)
        func(target_path)

    shutil.rmtree(path, onexc=_handle_remove_readonly)


def _dir_size_bytes(root: Path) -> int:
    """Compute total bytes currently written under root (including .git packfiles)."""
    total = 0
    for current_dir, _dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current_dir)
        for filename in filenames:
            try:
                total += (current_path / filename).lstat().st_size
            except OSError:
                # Files may be renamed or removed transiently by git during clone/fetch.
                continue
    return total


def _kill_process(proc: subprocess.Popen) -> None:
    """Stop a running git subprocess immediately and reap it."""
    if proc.poll() is not None:
        return
    try:
        proc.kill()
        proc.wait(timeout=5)
    except OSError:
        pass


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


def _read_temp_output(stream) -> str:
    stream.seek(0)
    return stream.read().decode("utf-8", errors="replace")


def _run_monitored_git(
    cmd: list[str],
    watch_root: Path,
    max_repo_bytes: int,
    timeout_seconds: int,
    action_label: str,
) -> None:
    """Run a git network command enforcing live directory size and timeout limits."""
    deadline = time.monotonic() + timeout_seconds
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=stdout_file,
                stderr=stderr_file,
                env=_git_env(),
            )
        except OSError as exc:
            raise CloneError(
                f"Could not execute git {action_label}: {redact_log_message(str(exc))}"
            ) from exc

        while proc.poll() is None:
            if _dir_size_bytes(watch_root) > max_repo_bytes:
                _kill_process(proc)
                raise RepoLimitError(
                    f"Repository exceeded max_repo_bytes limit ({max_repo_bytes} bytes) during {action_label}."
                )
            if time.monotonic() > deadline:
                _kill_process(proc)
                raise CloneError(
                    f"{action_label.capitalize()} timed out after {timeout_seconds}s."
                )
            time.sleep(_CLONE_POLL_INTERVAL_SECONDS)

        # Catch fast operations that crossed the limit between polls.
        if _dir_size_bytes(watch_root) > max_repo_bytes:
            raise RepoLimitError(
                f"Repository exceeded max_repo_bytes limit ({max_repo_bytes} bytes) during {action_label}."
            )

        if proc.returncode != 0:
            stderr_text = _read_temp_output(stderr_file)
            stdout_text = _read_temp_output(stdout_file)
            raise CloneError(
                f"git {action_label} failed: {redact_log_message(stderr_text or stdout_text)}"
            )


def checkout_exact_commit(
    repo_path: Path,
    target_commit_sha: str,
    watch_root: Path,
    settings: Settings,
    protocol_file_allow: str = "never",
) -> str:
    """Ensure repo_path is checked out at target_commit_sha with live size and time limits."""
    sha = target_commit_sha.strip().lower()
    if not _SHA_RE.match(sha):
        raise CloneError(f"Invalid target commit SHA: {target_commit_sha!r}")

    current_sha = _read_commit_sha(repo_path, timeout_seconds=10)
    if current_sha == sha:
        return current_sha

    fetch_cmd = [
        "git",
        "-c",
        "core.symlinks=false",
        "-c",
        "http.followRedirects=false",
        "-c",
        f"protocol.file.allow={protocol_file_allow}",
        "-c",
        "submodule.recurse=false",
        "-C",
        str(repo_path),
        "fetch",
        "--depth",
        "1",
        "--no-tags",
        "origin",
        sha,
    ]
    try:
        _run_monitored_git(
            cmd=fetch_cmd,
            watch_root=watch_root,
            max_repo_bytes=settings.max_repo_bytes,
            timeout_seconds=settings.clone_timeout_seconds,
            action_label="fetch",
        )
    except CloneError as exc:
        raise CloneError(f"Failed to fetch indexed commit {sha}: {exc}") from exc

    checkout_res = subprocess.run(
        [
            "git",
            "-c",
            "core.symlinks=false",
            "-C",
            str(repo_path),
            "checkout",
            "--detach",
            "--force",
            "FETCH_HEAD",
        ],
        capture_output=True,
        text=True,
        timeout=min(30, settings.clone_timeout_seconds),
        env=_git_env(),
        check=False,
    )
    if checkout_res.returncode != 0:
        raise CloneError(
            f"Failed to checkout indexed commit {sha}: "
            f"{redact_log_message(checkout_res.stderr or checkout_res.stdout)}"
        )

    checked_out = _read_commit_sha(repo_path, timeout_seconds=10)
    if checked_out != sha:
        raise CloneError(
            f"Checked out commit {checked_out} does not match indexed commit {sha}."
        )
    return checked_out


@contextmanager
def clone_repository(
    raw_url: str,
    settings: Settings,
    verify_remote: bool = True,
    target_commit_sha: str | None = None,
) -> Iterator[ClonedRepo]:
    """Validate, shallow-clone with live size/time limits, and always delete temp files."""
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
        _run_monitored_git(
            cmd=cmd,
            watch_root=temp_root,
            max_repo_bytes=settings.max_repo_bytes,
            timeout_seconds=settings.clone_timeout_seconds,
            action_label="clone",
        )

        if target_commit_sha is not None:
            commit_sha = checkout_exact_commit(
                repo_path=repo_dir,
                target_commit_sha=target_commit_sha,
                watch_root=temp_root,
                settings=settings,
                protocol_file_allow="never",
            )
        else:
            commit_sha = _read_commit_sha(repo_dir, timeout_seconds=10)

        symlink_paths = list_git_symlink_paths(repo_dir)
        yield ClonedRepo(
            path=repo_dir,
            commit_sha=commit_sha,
            parsed_url=parsed_url,
            symlink_paths=symlink_paths,
        )
    finally:
        _safe_rmtree(temp_root)
