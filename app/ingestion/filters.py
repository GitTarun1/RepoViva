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
_BINARY_SNIFF_BYTES = 8192
_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv"}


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

            language = LANGUAGE_BY_EXTENSION.get(file_path.suffix.lower())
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
