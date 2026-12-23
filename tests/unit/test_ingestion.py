"""Unit tests for file filtering limits and guaranteed clone temp-dir cleanup."""

from pathlib import Path
import subprocess
import pytest

from app.config import Settings
from app.ingestion.cloner import CloneError, clone_repository
from app.ingestion.filters import RepoLimitError, discover_source_files


def test_discover_source_files_filters_extensions_binary_and_large_files(tmp_path):
    settings = Settings(MAX_FILE_BYTES=100, MAX_FILE_COUNT=10, MAX_REPO_BYTES=10_000)

    (tmp_path / "main.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    (tmp_path / "App.java").write_text("class App {}\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# readme\n", encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"print('hi')\x00\x01\x02")
    (tmp_path / "huge.py").write_text("x = 1\n" * 40, encoding="utf-8")

    files, errors, total_bytes = discover_source_files(tmp_path, settings)
    rel_paths = [f.rel_path for f in files]
    assert rel_paths == ["App.java", "main.py"]
    assert total_bytes > 0

    error_types = {e.file_path: e.error_type for e in errors}
    assert error_types["binary.py"] == "binary_skipped"
    assert error_types["huge.py"] == "file_too_large"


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
