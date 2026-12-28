"""Safe source file discovery: language allowlist, symlink/binary skipping, size/count limits."""

from dataclasses import dataclass
import os
from pathlib import Path

from app.config import Settings
from app.security import is_safe_relative_path

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".java": "java",
}
_DEPENDENCY_FILENAMES = frozenset(
    {
        "pyproject.toml",
        "package.json",
        "pom.xml",
        "build.gradle",
    }
)
_CONFIG_FILENAMES = _DEPENDENCY_FILENAMES | frozenset(
    {
        "dockerfile",
        "docker-compose.yml",
    }
)
_BINARY_SNIFF_BYTES = 8192
_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv"}


def is_env_file(filename: str) -> bool:
    """Return True for .env and .env.* files (never indexed)."""
    lower = filename.lower()
    return lower == ".env" or lower.startswith(".env.")


def classify_file_language(filename: str) -> str | None:
    """Map supported code, README, dependency, and container files to chunk languages."""
    if is_env_file(filename):
        return None
    lower = filename.lower()
    ext_lang = LANGUAGE_BY_EXTENSION.get(Path(lower).suffix)
    if ext_lang is not None:
        return ext_lang
    if lower.startswith("readme"):
        return "markdown"
    if (lower.startswith("requirements") and lower.endswith(".txt")) or lower in _CONFIG_FILENAMES:
        return "config"
    return None


def overview_file_priority(file_path: str) -> int | None:
    """Return prompt priority for README and dependency files (lower = higher priority)."""
    normalized = file_path.replace("\\", "/")
    parts = normalized.split("/")
    lower_name = parts[-1].lower()
    is_root = len(parts) == 1

    if lower_name.startswith("readme"):
        return 0 if is_root else 2
    if (lower_name.startswith("requirements") and lower_name.endswith(".txt")) or lower_name in _DEPENDENCY_FILENAMES:
        return 1 if is_root else 3
    return None


class RepoLimitError(ValueError):
    """Raised when a repository exceeds configured size or file count limits."""


@dataclass(frozen=True)
class DiscoveredFile:
    """A validated Python or Java source file ready for chunking."""

    path: Path
    rel_path: str
    language: str
    size_bytes: int


@dataclass(frozen=True)
class FileSkipError:
    """Structured record for a skipped file (persisted to indexing_errors)."""

    file_path: str
    stage: str
    error_type: str
    message: str


def is_binary_file(path: Path) -> bool:
    """Return True if the file starts with null bytes indicating binary content."""
    with path.open("rb") as f:
        sample = f.read(_BINARY_SNIFF_BYTES)
    return b"\x00" in sample


def discover_source_files(
    repo_root: Path,
    settings: Settings,
    symlink_paths: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[DiscoveredFile], list[FileSkipError], int]:
    """Walk repo safely and return (source_files, skip_errors, total_working_tree_bytes)."""
    source_files: list[DiscoveredFile] = []
    skip_errors: list[FileSkipError] = []
    total_repo_bytes = 0
    total_source_count = 0
    normalized_symlinks = {p.replace("\\", "/") for p in symlink_paths}

    for current_dir, dirnames, filenames in os.walk(repo_root, topdown=True, followlinks=False):
        current_path = Path(current_dir)

        # Prune ignored dirs and symlinked directories before descending.
        safe_dirnames: list[str] = []
        for dirname in sorted(dirnames):
            dir_path = current_path / dirname
            if dirname in _SKIP_DIRS:
                continue
            if dir_path.is_symlink():
                rel = dir_path.relative_to(repo_root).as_posix()
                skip_errors.append(
                    FileSkipError(rel, "filter", "symlink_skipped", "Skipped symlinked directory.")
                )
                continue
            safe_dirnames.append(dirname)
        dirnames[:] = safe_dirnames

        for filename in sorted(filenames):
            file_path = current_path / filename
            rel_path = file_path.relative_to(repo_root).as_posix()

            if file_path.is_symlink() or rel_path in normalized_symlinks or not is_safe_relative_path(repo_root, file_path):
                skip_errors.append(
                    FileSkipError(rel_path, "filter", "symlink_skipped", "Skipped symlink or unsafe path.")
                )
                continue

            try:
                stat_result = file_path.lstat()
            except OSError as exc:
                skip_errors.append(
                    FileSkipError(rel_path, "filter", "stat_error", str(exc))
                )
                continue

            size_bytes = stat_result.st_size
            total_repo_bytes += size_bytes
            if total_repo_bytes > settings.max_repo_bytes:
                raise RepoLimitError(
                    f"Repository exceeds max_repo_bytes limit ({settings.max_repo_bytes} bytes)."
                )

            language = classify_file_language(filename)
            if language is None:
                continue

            if size_bytes > settings.max_file_bytes:
                skip_errors.append(
                    FileSkipError(
                        rel_path,
                        "filter",
                        "file_too_large",
                        f"File size {size_bytes} exceeds max_file_bytes ({settings.max_file_bytes}).",
                    )
                )
                continue

            try:
                if is_binary_file(file_path):
                    skip_errors.append(
                        FileSkipError(rel_path, "filter", "binary_skipped", "Skipped binary file.")
                    )
                    continue
            except OSError as exc:
                skip_errors.append(
                    FileSkipError(rel_path, "filter", "read_error", str(exc))
                )
                continue

            total_source_count += 1
            if total_source_count > settings.max_file_count:
                raise RepoLimitError(
                    f"Repository exceeds max_file_count limit ({settings.max_file_count} source files)."
                )

            source_files.append(
                DiscoveredFile(
                    path=file_path,
                    rel_path=rel_path,
                    language=language,
                    size_bytes=size_bytes,
                )
            )

    return source_files, skip_errors, total_repo_bytes


def build_file_tree(
    repo_root: Path,
    symlink_paths: set[str] | frozenset[str] = frozenset(),
    max_lines: int = 120,
    max_chars: int = 2500,
) -> str:
    """Return a short sorted relative-path tree summary excluding ignored dirs, symlinks, and .env files."""
    normalized_symlinks = {p.replace("\\", "/") for p in symlink_paths}
    rel_paths: list[str] = []

    for current_dir, dirnames, filenames in os.walk(repo_root, topdown=True, followlinks=False):
        current_path = Path(current_dir)
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if d not in _SKIP_DIRS and not (current_path / d).is_symlink()
        ]
        for filename in sorted(filenames):
            if is_env_file(filename):
                continue
            file_path = current_path / filename
            rel_path = file_path.relative_to(repo_root).as_posix()
            if (
                file_path.is_symlink()
                or rel_path in normalized_symlinks
                or not is_safe_relative_path(repo_root, file_path)
            ):
                continue
            rel_paths.append(rel_path)

    rel_paths.sort()
    lines: list[str] = []
    used_chars = 0
    for idx, rel in enumerate(rel_paths):
        if idx >= max_lines or used_chars + len(rel) + 1 > max_chars:
            remaining = len(rel_paths) - idx
            lines.append(f"... ({remaining} more files)")
            break
        lines.append(rel)
        used_chars += len(rel) + 1
    return "\n".join(lines)
