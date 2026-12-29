"""Unit tests for URL validation, SSRF guards, safe paths, and secret masking."""

import socket
import httpx
import pytest

from app.security import (
    REDACTED,
    SecurityValidationError,
    assert_public_host,
    is_safe_relative_path,
    mask_secrets,
    validate_github_url,
    verify_github_repo_no_redirect,
)


class TestValidateGitHubURL:
    def test_accepts_canonical_url(self):
        parsed = validate_github_url("https://github.com/psf/requests")
        assert parsed.owner == "psf"
        assert parsed.name == "requests"
        assert parsed.canonical_url == "https://github.com/psf/requests"
        assert parsed.clone_url == "https://github.com/psf/requests.git"

    def test_normalizes_trailing_slash_and_dot_git(self):
        parsed = validate_github_url("  https://github.com/my-org/my_repo.v2.git/  ")
        assert parsed.canonical_url == "https://github.com/my-org/my_repo.v2"

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "http://github.com/owner/repo",
            "https://gitlab.com/owner/repo",
            "https://github.com.evil.com/owner/repo",
            "https://127.0.0.1/owner/repo",
            "https://localhost/owner/repo",
            "https://user:pass@github.com/owner/repo",
            "https://github.com:8443/owner/repo",
            "https://github.com/owner/repo?tab=readme",
            "https://github.com/owner/repo#readme",
            "https://github.com/owner/repo/tree/main",
            "https://github.com/owner",
            "https://github.com/owner/..",
            "https://github.com/owner/repo\nmalicious",
            "file:///etc/passwd",
        ],
    )
    def test_rejects_unsafe_or_invalid_urls(self, bad_url: str):
        with pytest.raises(SecurityValidationError):
            validate_github_url(bad_url)


class TestSSRFGuards:
    @pytest.mark.parametrize(
        "internal_ip",
        [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.5",
            "192.168.1.10",
            "169.254.169.254",
            "0.0.0.0",
            "::1",
            "::ffff:127.0.0.1",
        ],
    )
    def test_blocks_internal_resolved_ips(self, internal_ip: str):
        family = socket.AF_INET6 if ":" in internal_ip else socket.AF_INET

        def fake_resolver(_host, _port, type=None):  # noqa: A002
            return [(family, socket.SOCK_STREAM, 6, "", (internal_ip, 443))]

        with pytest.raises(SecurityValidationError):
            assert_public_host("github.com", resolver=fake_resolver)

    def test_allows_public_ip(self):
        def fake_resolver(_host, _port, type=None):  # noqa: A002
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("140.82.121.4", 443))]

        ips = assert_public_host("github.com", resolver=fake_resolver)
        assert ips == ["140.82.121.4"]

    def test_rejects_redirect_response(self, monkeypatch):
        monkeypatch.setattr("app.security.assert_public_host", lambda _host: ["140.82.121.4"])
        parsed = validate_github_url("https://github.com/owner/old-repo")

        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(301, headers={"Location": "http://127.0.0.1/secret"})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(SecurityValidationError, match="redirected"):
                verify_github_repo_no_redirect(parsed, http_client=client)

    def test_accepts_200_response(self, monkeypatch):
        monkeypatch.setattr("app.security.assert_public_host", lambda _host: ["140.82.121.4"])
        parsed = validate_github_url("https://github.com/owner/repo")

        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            verify_github_repo_no_redirect(parsed, http_client=client)


class TestSecretMasking:
    def test_masks_known_tokens_and_credentials(self):
        fake_gh = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
        fake_groq = "gsk_" + "xYz1234567890abcdefghij"
        fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
        sample = (
            f'token = "{fake_gh}"\n'
            f"GROQ_API_KEY={fake_groq}\n"
            f'aws = "{fake_aws}"\n'
            'password = "SuperSecretPassword123"\n'
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc123def456\n"
            "https://alice:hunter2pass@example.com/repo\n"
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
        )
        masked = mask_secrets(sample)
        assert fake_gh not in masked
        assert fake_groq not in masked
        assert fake_aws not in masked
        assert "SuperSecretPassword123" not in masked
        assert "hunter2pass" not in masked
        assert "MIIEowIBAAKCAQEA" not in masked
        assert REDACTED in masked

    def test_preserves_normal_code(self):
        code = "def add(a: int, b: int) -> int:\n    return a + b\n"
        assert mask_secrets(code) == code

    def test_masks_java_constants_annotated_python_and_json_secrets(self):
        sample = (
            'static final String JWT_SECRET = "my-super-secret-jwt-value";\n'
            'public static final String DB_PASSWORD = "javaDbPassword99";\n'
            'API_KEY: str = "py-annotated-api-key-123";\n'
            'signing_secret: str = \'py-single-quoted-secret\'\n'
            '{"password": "jsonPasswordValue42", "client_secret": "jsonClientSecret88"}\n'
        )
        masked = mask_secrets(sample)
        assert "my-super-secret-jwt-value" not in masked
        assert "javaDbPassword99" not in masked
        assert "py-annotated-api-key-123" not in masked
        assert "py-single-quoted-secret" not in masked
        assert "jsonPasswordValue42" not in masked
        assert "jsonClientSecret88" not in masked
        assert masked.count(REDACTED) == 6

    def test_does_not_mask_non_literal_code_expressions(self):
        code = (
            'token = request.headers.get("Authorization")\n'
            'password = bcrypt.hash(raw)\n'
            'secret_key = os.environ["SECRET_KEY"]\n'
            'API_KEY = os.getenv("API_KEY")\n'
            'JWT_SECRET = config.jwt_secret\n'
        )
        assert mask_secrets(code) == code

    def test_masks_yaml_properties_dockerfile_xml_gradle_and_db_urls(self):
        sample = (
            "  db_password: yamlDbPassword99\n"
            "  api-key: yamlApiKey12345 # inline note\n"
            "spring.datasource.password = propDbPass123\n"
            "mail.api_secret=propApiSecret99\n"
            "ENV DB_PASSWORD=dockerEqSecret123\n"
            "ENV API_TOKEN dockerSpaceSecret456\n"
            "<password>xmlPasswordValue77</password>\n"
            "<apiToken>xmlTokenValue88</apiToken>\n"
            '    storePassword "gradleStorePass11"\n'
            "    keyPassword 'gradleKeyPass22'\n"
            "postgresql://neondb_owner:npg_SuperSecret99@ep-demo.neon.tech/neondb?sslmode=require\n"
            "redis://:redisSecretPass123@cache.internal:6379/0\n"
            "mongodb+srv://admin:mongoSecret456@cluster0.example.net/app\n"
        )
        masked = mask_secrets(sample)
        for secret in (
            "yamlDbPassword99",
            "yamlApiKey12345",
            "propDbPass123",
            "propApiSecret99",
            "dockerEqSecret123",
            "dockerSpaceSecret456",
            "xmlPasswordValue77",
            "xmlTokenValue88",
            "gradleStorePass11",
            "gradleKeyPass22",
            "npg_SuperSecret99",
            "redisSecretPass123",
            "mongoSecret456",
        ):
            assert secret not in masked, f"Secret leaked: {secret}"
        assert masked.count(REDACTED) == 13
        assert "# inline note" in masked

    def test_does_not_mask_ordinary_yaml_properties_dockerfile_xml_gradle_or_placeholders(self):
        safe = (
            "max_tokens: 3000\n"
            "password: ${DB_PASSWORD}\n"
            "secret: true\n"
            "token: None\n"
            "password: str\n"
            "ENV APP_ENV=production\n"
            "ENV PYTHON_VERSION 3.13\n"
            "ENV API_KEY ${API_KEY}\n"
            "<name>RepoViva</name>\n"
            "<password>${DB_PASSWORD}</password>\n"
            '    implementation "org.springframework:spring-core:6.0"\n'
            '    storePassword System.getenv("KEYSTORE_PW")\n'
            "postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@db:5432/repoviva\n"
        )
        assert mask_secrets(safe) == safe


def test_is_safe_relative_path(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    inside = root / "app.py"
    inside.write_text("x = 1", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("y = 2", encoding="utf-8")

    assert is_safe_relative_path(root, inside) is True
    assert is_safe_relative_path(root, outside) is False
