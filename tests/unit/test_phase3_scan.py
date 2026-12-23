"""Unit tests for Phase 3 Semgrep/Gitleaks runners, own configs, redaction, and LLM explainer."""

import json
from pathlib import Path
import subprocess
import tomllib
import yaml
import pytest

from app.llm.base import LLMOutputError, LLMResponse
from app.scan.explainer import explain_finding
from app.scan.gitleaks import parse_gitleaks_json, run_gitleaks
from app.scan.semgrep import parse_semgrep_json, run_semgrep
from app.security import REDACTED

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def test_scanner_configs_exist_and_parse():
    semgrep_cfg = PROJECT_ROOT / "scanner_configs" / "semgrep_rules.yml"
    gitleaks_cfg = PROJECT_ROOT / "scanner_configs" / "gitleaks.toml"

    assert semgrep_cfg.is_file()
    parsed_yaml = yaml.safe_load(semgrep_cfg.read_text(encoding="utf-8"))
    assert len(parsed_yaml["rules"]) >= 8

    assert gitleaks_cfg.is_file()
    parsed_toml = tomllib.loads(gitleaks_cfg.read_text(encoding="utf-8"))
    assert len(parsed_toml["rules"]) >= 6


def test_gitleaks_config_extends_default_rules():
    gitleaks_cfg = PROJECT_ROOT / "scanner_configs" / "gitleaks.toml"
    parsed_toml = tomllib.loads(gitleaks_cfg.read_text(encoding="utf-8"))
    assert parsed_toml.get("extend", {}).get("useDefault") is True
    assert len(parsed_toml.get("rules", [])) >= 8


def test_semgrep_rules_do_not_mix_top_level_pattern_and_pattern_not():
    semgrep_cfg = PROJECT_ROOT / "scanner_configs" / "semgrep_rules.yml"
    parsed_yaml = yaml.safe_load(semgrep_cfg.read_text(encoding="utf-8"))
    for rule in parsed_yaml["rules"]:
        assert not ("pattern" in rule and "pattern-not" in rule), (
            f"Rule {rule['id']} mixes top-level 'pattern' and 'pattern-not'; wrap them in 'patterns:'."
        )


def test_parse_semgrep_json_masks_secrets_and_normalizes_paths(tmp_path):
    target_file = tmp_path / "src" / "app.py"
    fake_token = "gsk_" + "AbCdEfGhIjKlMnOpQrStUvWx"
    payload = {
        "results": [
            {
                "check_id": "repoviva-py-eval-exec",
                "path": str(target_file),
                "start": {"line": 10},
                "end": {"line": 10},
                "extra": {
                    "severity": "ERROR",
                    "message": f"Avoid eval near {fake_token}",
                    "lines": f'eval(x) # token="{fake_token}"',
                },
            }
        ]
    }
    findings = parse_semgrep_json(json.dumps(payload), tmp_path)
    assert len(findings) == 1
    f = findings[0]
    assert f.scanner == "semgrep"
    assert f.file_path == "src/app.py"
    assert f.start_line == 10
    assert fake_token not in f.raw_message
    assert fake_token not in f.snippet_masked
    assert REDACTED in f.snippet_masked


def test_parse_semgrep_json_reads_file_lines_when_requires_login_and_masks_private_key_block(tmp_path):
    target_dir = tmp_path / "repo"
    target_dir.mkdir()
    secret_body = "MIIEowIBAAKCAQEA_SUPER_SECRET_KEY_BODY"
    key_file = target_dir / "keys.py"
    key_file.write_text(
        "KEY = '''\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        f"{secret_body}\n"
        "-----END RSA PRIVATE KEY-----\n"
        "'''\n"
        "eval(KEY)\n",
        encoding="utf-8",
    )
    payload = {
        "results": [
            {
                "check_id": "repoviva-py-eval-exec",
                "path": str(key_file),
                "start": {"line": 3},
                "end": {"line": 3},
                "extra": {
                    "severity": "ERROR",
                    "message": "Matched inside private key block.",
                    "lines": "requires login",
                },
            },
            {
                "check_id": "repoviva-py-eval-exec",
                "path": str(key_file),
                "start": {"line": 6},
                "end": {"line": 6},
                "extra": {
                    "severity": "ERROR",
                    "message": "Avoid eval.",
                    "lines": "requires login",
                },
            },
        ]
    }
    findings = parse_semgrep_json(json.dumps(payload), target_dir)
    assert len(findings) == 2
    # Line 3 is inside a multi-line PEM private key block — whole-file masking MUST redact it!
    assert findings[0].snippet_masked != "requires login"
    assert secret_body not in findings[0].snippet_masked
    assert REDACTED in findings[0].snippet_masked
    # Line 6 is real code read from disk.
    assert findings[1].snippet_masked == "eval(KEY)"


def test_run_semgrep_uses_own_config_flags_and_handles_missing_binary(tmp_path, monkeypatch):
    cfg = tmp_path / "our_rules.yml"
    cfg.write_text("rules: []\n", encoding="utf-8")
    captured_cmd: list[str] = []

    def fake_run(cmd, **_kwargs):
        if cmd[1] == "--version":
            return subprocess.CompletedProcess(cmd, 0, stdout="1.99.0\n", stderr="")
        captured_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"results": []}', stderr="")

    monkeypatch.setattr("app.scan.semgrep.subprocess.run", fake_run)
    res = run_semgrep(tmp_path, cfg, binary="semgrep")
    assert res.status == "completed"
    assert "--config" in captured_cmd
    assert str(cfg.resolve()) in captured_cmd
    assert "--metrics=off" in captured_cmd
    assert "--disable-nosem" in captured_cmd
    assert "--no-git-ignore" in captured_cmd
    assert res.scanner_version == "1.99.0"

    def missing_bin(*_args, **_kwargs):
        raise FileNotFoundError("semgrep not found")

    monkeypatch.setattr("app.scan.semgrep.subprocess.run", missing_bin)
    unavail = run_semgrep(tmp_path, cfg, binary="semgrep")
    assert unavail.status == "unavailable"
    assert "not installed" in (unavail.error_message or "")


def test_parse_gitleaks_json_redacts_reported_secret(tmp_path):
    secret = "ghp_" + "9876543210abcdefghijklmno"
    report = [
        {
            "RuleID": "github-token",
            "Description": "GitHub token detected",
            "File": str(tmp_path / "config.py"),
            "StartLine": 4,
            "EndLine": 4,
            "Secret": secret,
            "Match": f'GITHUB_TOKEN = "{secret}"',
        }
    ]
    findings = parse_gitleaks_json(json.dumps(report), tmp_path)
    assert len(findings) == 1
    assert findings[0].scanner == "gitleaks"
    assert findings[0].file_path == "config.py"
    assert secret not in findings[0].snippet_masked
    assert REDACTED in findings[0].snippet_masked


def test_run_gitleaks_uses_dir_mode_and_own_config(tmp_path, monkeypatch):
    cfg = tmp_path / "our_gitleaks.toml"
    cfg.write_text('title = "test"\n', encoding="utf-8")
    captured_cmd: list[str] = []

    def fake_run(cmd, **_kwargs):
        if len(cmd) > 1 and cmd[1] == "version":
            return subprocess.CompletedProcess(cmd, 0, stdout="8.21.2\n", stderr="")
        captured_cmd.extend(cmd)
        report_idx = cmd.index("--report-path") + 1
        Path(cmd[report_idx]).write_text("[]", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("app.scan.gitleaks.subprocess.run", fake_run)
    res = run_gitleaks(tmp_path, cfg, binary="gitleaks")
    assert res.status == "completed"
    assert captured_cmd[1] == "dir"
    assert "--config" in captured_cmd
    assert str(cfg.resolve()) in captured_cmd
    assert "--ignore-gitleaks-allow" in captured_cmd
    assert res.scanner_version == "8.21.2"


def test_prepare_scan_directory_removes_repo_ignore_files_and_writes_ours(tmp_path):
    from app.scan.service import prepare_scan_directory

    repo = tmp_path / "cloned_repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "src").mkdir()
    (repo / ".semgrepignore").write_text("*\n", encoding="utf-8")
    (repo / "src" / ".semgrepignore").write_text("bad.py\n", encoding="utf-8")
    (repo / ".gitleaksignore").write_text("fp1\n", encoding="utf-8")
    (repo / "src" / ".gitleaksignore").write_text("fp2\n", encoding="utf-8")
    # Also ensure normal files and .git are untouched.
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    # Outside file with same name must never be touched.
    outside = tmp_path / ".gitleaksignore"
    outside.write_text("keep-me\n", encoding="utf-8")

    semgrep_ignore = PROJECT_ROOT / "scanner_configs" / "semgrepignore"
    assert semgrep_ignore.is_file()
    prepare_scan_directory(repo, semgrep_ignore)

    assert not (repo / "src" / ".semgrepignore").exists()
    assert not (repo / ".gitleaksignore").exists()
    assert not (repo / "src" / ".gitleaksignore").exists()
    assert (repo / ".semgrepignore").read_text(encoding="utf-8").strip() == ".git/"
    assert (repo / "src" / "app.py").exists()
    assert (repo / ".git" / "HEAD").exists()
    assert outside.exists()


def test_explain_finding_validates_json_and_raises_on_invalid_output():
    class _GoodLLM:
        def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
            assert json_mode is True
            assert "<untrusted_finding" in user_prompt
            return LLMResponse(
                text='{"explanation": "eval runs arbitrary code.", "recommendation": "Use ast.literal_eval."}',
                model="fake-groq",
            )

    class _BadLLM:
        def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
            return LLMResponse(text="not valid json", model="fake-groq")

    result = explain_finding(
        scanner="semgrep",
        rule_id="repoviva-py-eval-exec",
        severity="ERROR",
        file_path="app.py",
        start_line=12,
        end_line=12,
        raw_message="Avoid eval",
        snippet_masked="eval(user_input)",
        llm=_GoodLLM(),
    )
    assert "arbitrary code" in result.explanation
    assert "literal_eval" in result.recommendation
    assert result.model == "fake-groq"

    with pytest.raises(LLMOutputError, match="invalid JSON"):
        explain_finding(
            scanner="semgrep",
            rule_id="repoviva-py-eval-exec",
            severity="ERROR",
            file_path="app.py",
            start_line=12,
            end_line=12,
            raw_message="Avoid eval",
            snippet_masked="eval(user_input)",
            llm=_BadLLM(),
        )
