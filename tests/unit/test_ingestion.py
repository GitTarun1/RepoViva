"""Unit tests for file filtering limits and guaranteed clone temp-dir cleanup."""

from pathlib import Path
import subprocess
import pytest

from app.config import Settings
from app.ingestion.cloner import CloneError, clone_repository
from app.ingestion.filters import RepoLimitError, discover_source_files


def test_discover_source_files_filters_extensions_binary_and_large_files(tmp_path):
    settings = Settings(MAX_FILE_BYTES=100, MAX_FILE_COUNT=20, MAX_REPO_BYTES=10_000)

    (tmp_path / "main.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    (tmp_path / "App.java").write_text("class App {}\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# readme\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("fastapi==0.168.4\n", encoding="utf-8")
    (tmp_path / "requirements-dev.txt").write_text("pytest==9.2.0\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (tmp_path / "package.json").write_text('{"name":"demo"}\n', encoding="utf-8")
    (tmp_path / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    (tmp_path / "build.gradle").write_text("plugins {}\n", encoding="utf-8")
    (tmp_path / "Dockerfile").write_text("FROM python:3.13-slim\n", encoding="utf-8")
    (tmp_path / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=should_never_be_indexed\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("SECRET=also_skip\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("plain notes\n", encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"print('hi')\x00\x01\x02")
    (tmp_path / "huge.py").write_text("x = 1\n" * 40, encoding="utf-8")

    files, errors, total_bytes = discover_source_files(tmp_path, settings)
    by_path = {f.rel_path: f.language for f in files}
    assert by_path == {
        "App.java": "java",
        "Dockerfile": "config",
        "README.md": "markdown",
        "build.gradle": "config",
        "docker-compose.yml": "config",
        "main.py": "python",
        "package.json": "config",
        "pom.xml": "config",
        "pyproject.toml": "config",
        "requirements-dev.txt": "config",
        "requirements.txt": "config",
    }
    assert ".env" not in by_path
    assert ".env.local" not in by_path
    assert "notes.txt" not in by_path
    assert total_bytes > 0

    error_types = {e.file_path: e.error_type for e in errors}
    assert error_types["binary.py"] == "binary_skipped"
    assert error_types["huge.py"] == "file_too_large"


def test_build_file_tree_excludes_env_and_truncates(tmp_path):
    from app.ingestion.filters import build_file_tree

    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# hi\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=nope\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("SECRET=\n", encoding="utf-8")
    (tmp_path / "extra.py").write_text("y = 2\n", encoding="utf-8")

    full_tree = build_file_tree(tmp_path, symlink_paths={"app/main.py"})
    assert "README.md" in full_tree
    assert "extra.py" in full_tree
    assert ".env" not in full_tree
    assert "app/main.py" not in full_tree

    short_tree = build_file_tree(tmp_path, max_lines=1)
    assert "... (2 more files)" in short_tree


def test_discover_source_files_enforces_max_file_count(tmp_path):
    settings = Settings(MAX_FILE_COUNT=1, MAX_FILE_BYTES=1000, MAX_REPO_BYTES=10_000)
    (tmp_path / "a.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("b = 2\n", encoding="utf-8")

    with pytest.raises(RepoLimitError, match="max_file_count"):
        discover_source_files(tmp_path, settings)


def test_discover_source_files_enforces_max_repo_bytes(tmp_path):
    settings = Settings(MAX_FILE_COUNT=10, MAX_FILE_BYTES=1000, MAX_REPO_BYTES=20)
    (tmp_path / "notes.md").write_text("x" * 50, encoding="utf-8")

    with pytest.raises(RepoLimitError, match="max_repo_bytes"):
        discover_source_files(tmp_path, settings)


def test_clone_repository_uses_safe_flags_and_cleans_temp_on_failure(monkeypatch):
    created_dirs: list[Path] = []
    captured_cmd: list[str] = []
    captured_env: dict[str, str] = {}

    orig_mkdtemp = __import__("tempfile").mkdtemp

    def tracking_mkdtemp(prefix="repoviva_"):
        d = orig_mkdtemp(prefix=prefix)
        created_dirs.append(Path(d))
        return d

    class _FakeProc:
        def __init__(self):
            self.returncode = 128

        def poll(self):
            return self.returncode

        def kill(self):
            pass

        def wait(self, timeout=None):
            return self.returncode

    def failing_popen(cmd, stdout=None, stderr=None, env=None, **_kwargs):
        captured_cmd.extend(cmd)
        if env:
            captured_env.update(env)
        # Simulate a partial clone leaving a file behind before failing.
        dest = Path(cmd[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "partial.txt").write_text("leftover", encoding="utf-8")
        if stderr is not None:
            stderr.write(b"clone failed")
        return _FakeProc()

    monkeypatch.setattr("app.ingestion.cloner.tempfile.mkdtemp", tracking_mkdtemp)
    monkeypatch.setattr("app.ingestion.cloner.subprocess.Popen", failing_popen)

    settings = Settings()
    with pytest.raises(CloneError, match="clone failed"):
        with clone_repository("https://github.com/owner/repo", settings, verify_remote=False):
            pass

    assert "--depth" in captured_cmd
    assert "--no-recurse-submodules" in captured_cmd
    assert "core.symlinks=false" in captured_cmd
    assert "http.followRedirects=false" in captured_cmd
    assert "protocol.file.allow=never" in captured_cmd
    assert captured_env["GIT_LFS_SKIP_SMUDGE"] == "1"
    assert captured_env["GIT_TERMINAL_PROMPT"] == "0"
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()


def test_clone_repository_aborts_during_clone_when_repo_exceeds_max_bytes(monkeypatch):
    import sys

    created_dirs: list[Path] = []
    orig_mkdtemp = __import__("tempfile").mkdtemp
    orig_popen = subprocess.Popen
    killed = {"flag": False}

    def tracking_mkdtemp(prefix="repoviva_"):
        d = orig_mkdtemp(prefix=prefix)
        created_dirs.append(Path(d))
        return d

    def fake_popen(cmd, stdout=None, stderr=None, env=None, **_kwargs):
        dest = Path(cmd[-1])
        # Real child process that writes > max_repo_bytes slowly (stays alive long enough to kill).
        script = (
            "import pathlib, time; "
            f"d = pathlib.Path({str(dest)!r}); "
            "d.mkdir(parents=True, exist_ok=True); "
            "(d / 'pack.bin').write_bytes(b'x' * 5000); "
            "time.sleep(10)"
        )
        proc = orig_popen([sys.executable, "-c", script], stdout=stdout, stderr=stderr, env=env)
        orig_kill = proc.kill

        def tracked_kill():
            killed["flag"] = True
            return orig_kill()

        proc.kill = tracked_kill
        return proc

    monkeypatch.setattr("app.ingestion.cloner.tempfile.mkdtemp", tracking_mkdtemp)
    monkeypatch.setattr("app.ingestion.cloner.subprocess.Popen", fake_popen)

    settings = Settings(MAX_REPO_BYTES=1000, CLONE_TIMEOUT_SECONDS=15)
    with pytest.raises(RepoLimitError, match="max_repo_bytes"):
        with clone_repository("https://github.com/owner/huge-repo", settings, verify_remote=False):
            pass

    assert killed["flag"] is True
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"git {' '.join(args)} failed: {res.stderr or res.stdout}"
    return res.stdout.strip()


def test_checkout_exact_commit_checks_out_older_sha_and_fails_on_missing(tmp_path):
    from app.ingestion.cloner import checkout_exact_commit

    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-b", "main")
    _git(origin, "config", "user.email", "test@example.com")
    _git(origin, "config", "user.name", "Test")

    (origin / "app.py").write_text("VERSION = 1\n", encoding="utf-8")
    _git(origin, "add", "app.py")
    _git(origin, "commit", "-m", "v1")
    v1_sha = _git(origin, "rev-parse", "HEAD")

    (origin / "app.py").write_text("VERSION = 2\n", encoding="utf-8")
    _git(origin, "add", "app.py")
    _git(origin, "commit", "-m", "v2")
    v2_sha = _git(origin, "rev-parse", "HEAD")
    assert v1_sha != v2_sha

    # Allow fetch of arbitrary commit SHAs from local test origin (required by Git for non-tip fetches).
    _git(origin, "config", "uploadpack.allowReachableSHA1InWant", "true")
    _git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")

    clone_dir = tmp_path / "clone"
    _git(tmp_path, "clone", "--depth", "1", f"file:///{origin.as_posix()}", str(clone_dir))
    assert _git(clone_dir, "rev-parse", "HEAD") == v2_sha

    settings = Settings(MAX_REPO_BYTES=10_000_000, CLONE_TIMEOUT_SECONDS=15)
    # Test git helper step directly without weakening production clone_repository URL/protocol rules.
    checkout_exact_commit(
        repo_path=clone_dir,
        target_commit_sha=v1_sha,
        watch_root=clone_dir,
        settings=settings,
        protocol_file_allow="always",
    )
    assert _git(clone_dir, "rev-parse", "HEAD") == v1_sha
    assert (clone_dir / "app.py").read_text(encoding="utf-8").strip() == "VERSION = 1"

    # Missing commit SHA must fail clearly with CloneError.
    with pytest.raises(CloneError, match="Failed to fetch indexed commit"):
        checkout_exact_commit(
            repo_path=clone_dir,
            target_commit_sha="0" * 40,
            watch_root=clone_dir,
            settings=settings,
            protocol_file_allow="always",
        )


def test_checkout_exact_commit_enforces_repo_size_limit(tmp_path):
    from app.ingestion.cloner import checkout_exact_commit

    origin = tmp_path / "origin_big"
    origin.mkdir()
    _git(origin, "init", "-b", "main")
    _git(origin, "config", "user.email", "test@example.com")
    _git(origin, "config", "user.name", "Test")
    (origin / "a.txt").write_text("x" * 2000, encoding="utf-8")
    _git(origin, "add", "a.txt")
    _git(origin, "commit", "-m", "v1")
    v1_sha = _git(origin, "rev-parse", "HEAD")
    (origin / "a.txt").write_text("y" * 2000, encoding="utf-8")
    _git(origin, "add", "a.txt")
    _git(origin, "commit", "-m", "v2")
    _git(origin, "config", "uploadpack.allowReachableSHA1InWant", "true")

    clone_dir = tmp_path / "clone_big"
    _git(tmp_path, "clone", "--depth", "1", f"file:///{origin.as_posix()}", str(clone_dir))

    tiny_settings = Settings(MAX_REPO_BYTES=100, CLONE_TIMEOUT_SECONDS=15)
    with pytest.raises(RepoLimitError, match="max_repo_bytes"):
        checkout_exact_commit(
            repo_path=clone_dir,
            target_commit_sha=v1_sha,
            watch_root=clone_dir,
            settings=tiny_settings,
            protocol_file_allow="always",
        )


def test_git_mode_120000_symlinks_are_detected_and_skipped(tmp_path):
    from app.ingestion.cloner import list_git_symlink_paths

    repo = tmp_path / "sym_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "core.symlinks", "false")

    (repo / "real.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "real.py")

    # Create a real Git symlink object (mode 120000) without needing OS symlink privileges.
    blob_sha = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=str(repo),
        input="/etc/passwd",
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"120000,{blob_sha},link_to_secret.py")
    _git(repo, "commit", "-m", "add symlink")
    # With core.symlinks=false, checkout writes a regular text file containing "/etc/passwd".
    _git(repo, "checkout", "--", "link_to_secret.py")
    assert not (repo / "link_to_secret.py").is_symlink()
    assert (repo / "link_to_secret.py").read_text(encoding="utf-8") == "/etc/passwd"

    symlinks = list_git_symlink_paths(repo)
    assert "link_to_secret.py" in symlinks
    assert "real.py" not in symlinks

    settings = Settings()
    files, errors, _total = discover_source_files(repo, settings, symlink_paths=symlinks)
    assert [f.rel_path for f in files] == ["real.py"]
    assert any(e.file_path == "link_to_secret.py" and e.error_type == "symlink_skipped" for e in errors)
