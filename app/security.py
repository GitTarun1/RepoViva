"""Security guards: URL validation, SSRF checks, safe paths, and secret masking."""

from dataclasses import dataclass
import ipaddress
from pathlib import Path
import re
import socket
from typing import Callable
from urllib.parse import urlsplit

import httpx

ALLOWED_HOST = "github.com"

# GitHub allows alphanumeric characters, hyphens, and underscores/dots in repo names.
_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")

# Pre-compiled secret masking patterns (applied before storage, logging, and LLM calls).
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_KNOWN_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # GitHub tokens
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    # Groq / OpenAI / Anthropic / Hugging Face keys
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    # AWS access key IDs
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    # Slack tokens
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    # Google API keys
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    # JWTs
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(authorization\s*[:=]\s*['\"]?(?:bearer|basic)\s+)[^\s'\"]+",
)
_URL_CREDENTIALS_RE = re.compile(
    r"(?i)((?:https?|postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?|mssql|oracle)://)"
    r"([^/\s:@]*):((?!\$\{|<)[^/\s@]+)@"
)
_SECRET_KEY_NAME = (
    r"[A-Za-z0-9_]*(?:"
    r"api[_-]?key|secret[_-]?key|client[_-]?secret|private[_-]?key|"
    r"signing[_-]?secret|jwt[_-]?secret|encryption[_-]?key|"
    r"access[_-]?token|auth[_-]?token|refresh[_-]?token|bearer[_-]?token|id[_-]?token|"
    r"db[_-]?pass(?:word)?|password|passwd|secret|token"
    r")[A-Za-z0-9_]*"
)
_CONFIG_SECRET_WORD = (
    r"(?:"
    r"api[_-]?key|secret[_-]?key|client[_-]?secret|private[_-]?key|"
    r"signing[_-]?secret|jwt[_-]?secret|encryption[_-]?key|"
    r"access[_-]?token|auth[_-]?token|refresh[_-]?token|bearer[_-]?token|id[_-]?token|"
    r"db[_-]?pass(?:word)?|storepassword|keypassword|password|passwd|passphrase|secret|token"
    r")"
)
_PLACEHOLDER_VALUE = r"(?:<|\$|your_|changeme|example|placeholder|none|null)"
_CONFIG_PLACEHOLDER_VALUE = (
    r"(?:<|\$|%\{|your_|changeme|example|placeholder|"
    r"(?:true|false|none|null|str|int|bool|float|bytes|string|integer|boolean|number|any|object)\b)"
)

# Matches code assignments with a quoted string literal ONLY:
# - Java: static final String JWT_SECRET = "value";
# - Python annotated: API_KEY: str = "value"
# - Plain assignments: password = "value"
# Does NOT match expressions like os.environ[...], bcrypt.hash(raw), or request.headers.get(...).
_ASSIGNED_SECRET_LITERAL_RE = re.compile(
    rf"(?i)\b({_SECRET_KEY_NAME})"
    rf"(\s*(?::\s*[A-Za-z_][A-Za-z0-9_.\[\], |]*?)?\s*=\s*)"
    rf"(['\"])(?!{_PLACEHOLDER_VALUE})([^'\"\n]{{6,}})\3",
)
# Matches JSON/dict entries with quoted key and quoted literal value:
# - {"password": "value", "client_secret": "value"}
_QUOTED_KEY_SECRET_LITERAL_RE = re.compile(
    rf"(?i)(['\"])({_SECRET_KEY_NAME})\1"
    rf"(\s*:\s*)"
    rf"(['\"])(?!{_PLACEHOLDER_VALUE})([^'\"\n]{{6,}})\4",
)
# Matches strict dotenv-style lines ONLY (ALL_CAPS key, no spaces around '=', no code punctuation).
_ENV_SECRET_RE = re.compile(
    r"(?m)^([ \t]*(?:export[ \t]+)?"
    r"[A-Z][A-Z0-9_]*(?:API_KEY|SECRET|PASSWORD|PASSWD|TOKEN|PRIVATE_KEY)[A-Z0-9_]*=)"
    r"(?!['\"]?(?:<|\$|your_|changeme|example|placeholder|none|null))"
    r"([^\s#()\[\]{}]{6,})[ \t]*$",
)
# Matches Dockerfile ENV in both forms: `ENV KEY=value` and `ENV KEY value`.
_DOCKERFILE_ENV_RE = re.compile(
    rf"(?im)^([ \t]*ENV[ \t]+[A-Za-z0-9_]*{_CONFIG_SECRET_WORD}(?:[ \t]*=[ \t]*|[ \t]+))"
    rf"(['\"]?)(?!{_CONFIG_PLACEHOLDER_VALUE})([^\s'\"#]{{4,}})\2([ \t]*)$",
)
# Matches unquoted YAML secret entries while skipping types/booleans/placeholders/pure numbers.
_YAML_UNQUOTED_SECRET_RE = re.compile(
    rf"(?im)^([ \t]*[A-Za-z0-9_.-]*{_CONFIG_SECRET_WORD}[ \t]*:[ \t]*)"
    rf"(?!['\"]|{_CONFIG_PLACEHOLDER_VALUE}|\d+[ \t]*(?:#.*)?$)"
    rf"([^\s#'\"()\[\]{{}},;]{{4,}})([ \t]*#.*)?$",
)
# Matches unquoted .properties entries (dotted key or no spaces around '='), never normal code.
_PROPERTIES_UNQUOTED_SECRET_RE = re.compile(
    rf"(?im)^([ \t]*(?:[A-Za-z0-9_-]+\.[A-Za-z0-9_.-]*{_CONFIG_SECRET_WORD}[ \t]*=[ \t]*|"
    rf"[A-Za-z0-9_-]*{_CONFIG_SECRET_WORD}=))"
    rf"(?!['\"]|{_CONFIG_PLACEHOLDER_VALUE}|\d+[ \t]*(?:#.*)?$)"
    rf"([^\s#'\"()\[\]{{}},;]{{4,}})([ \t]*#.*)?$",
)
# Matches XML elements whose tag name ends with a secret word: <password>...</password>.
_XML_SECRET_TAG_RE = re.compile(
    rf"(?is)(<([A-Za-z0-9_.:-]*{_CONFIG_SECRET_WORD})(?:\s+[^>]*)?>)"
    rf"(\s*)(?!{_CONFIG_PLACEHOLDER_VALUE})([^<\s][^<]{{3,}}?)(\s*</\2>)",
)
# Matches Gradle Groovy/Kotlin DSL string-literal calls without '=' (e.g. storePassword "...").
_GRADLE_SECRET_RE = re.compile(
    rf"(?im)^([ \t]*[A-Za-z0-9_]*{_CONFIG_SECRET_WORD}[ \t]+)"
    rf"(['\"])(?!{_PLACEHOLDER_VALUE})([^'\"\n]{{4,}})\2[ \t]*$",
)

REDACTED = "[REDACTED]"


class SecurityValidationError(ValueError):
    """Raised when a URL, host, or path fails security validation."""


@dataclass(frozen=True)
class ParsedRepoURL:
    """Validated canonical GitHub repository URL."""

    owner: str
    name: str
    canonical_url: str
    clone_url: str


def validate_github_url(raw_url: str) -> ParsedRepoURL:
    """Validate and canonicalize a public https://github.com/owner/repo URL."""
    url = raw_url.strip()
    if not url or any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise SecurityValidationError("URL must be a non-empty string without control characters.")

    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise SecurityValidationError("Only https:// GitHub URLs are allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise SecurityValidationError("URLs with embedded credentials are not allowed.")
    if parsed.port is not None:
        raise SecurityValidationError("Custom ports are not allowed.")
    if (parsed.hostname or "").lower() != ALLOWED_HOST:
        raise SecurityValidationError("Only public https://github.com/owner/repo URLs are allowed.")
    if parsed.query or parsed.fragment:
        raise SecurityValidationError("Query strings and URL fragments are not allowed.")

    path = parsed.path.strip("/")
    parts = path.split("/")
    if len(parts) != 2:
        raise SecurityValidationError("URL must match https://github.com/owner/repo exactly.")

    owner, repo = parts
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not _OWNER_RE.match(owner):
        raise SecurityValidationError(f"Invalid GitHub owner name: {owner!r}.")
    if repo in {"", ".", ".."} or ".." in repo or not _REPO_RE.match(repo):
        raise SecurityValidationError(f"Invalid GitHub repository name: {repo!r}.")

    canonical_url = f"https://github.com/{owner}/{repo}"
    clone_url = f"{canonical_url}.git"
    return ParsedRepoURL(
        owner=owner,
        name=repo,
        canonical_url=canonical_url,
        clone_url=clone_url,
    )


def _is_disallowed_ip(raw_ip: str) -> bool:
    """Return True if an IP is loopback, private, link-local, multicast, reserved, or unspecified."""
    ip = ipaddress.ip_address(raw_ip)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        not ip.is_global
        or ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def assert_public_host(
    hostname: str,
    resolver: Callable[..., list[tuple]] = socket.getaddrinfo,
) -> list[str]:
    """Resolve hostname and fail if any returned IP is internal or non-public."""
    if not hostname or hostname.lower() != ALLOWED_HOST:
        raise SecurityValidationError(f"Host {hostname!r} is not allowed.")

    try:
        records = resolver(hostname, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SecurityValidationError(f"Could not resolve {hostname}: {exc}") from exc

    ips: list[str] = []
    for record in records:
        sockaddr = record[4]
        ip_str = sockaddr[0]
        if _is_disallowed_ip(ip_str):
            raise SecurityValidationError(
                f"Blocked non-public IP address resolved for {hostname}: {ip_str}"
            )
        ips.append(ip_str)

    if not ips:
        raise SecurityValidationError(f"No IP addresses resolved for {hostname}.")
    return ips


def verify_github_repo_no_redirect(
    parsed_url: ParsedRepoURL,
    http_client: httpx.Client | None = None,
    timeout_seconds: float = 10.0,
) -> None:
    """Verify the repo responds without redirecting and is publicly reachable."""
    assert_public_host(ALLOWED_HOST)

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=timeout_seconds, follow_redirects=False)
    try:
        response = client.head(parsed_url.canonical_url, follow_redirects=False)
    except httpx.HTTPError as exc:
        raise SecurityValidationError(f"Could not reach repository URL: {exc}") from exc
    finally:
        if owns_client:
            client.close()

    if 300 <= response.status_code < 400:
        raise SecurityValidationError(
            "Repository URL redirected. Please provide the exact canonical public GitHub URL."
        )
    if response.status_code == 404:
        raise SecurityValidationError("Repository not found or not public on GitHub.")
    if response.status_code >= 400:
        raise SecurityValidationError(
            f"GitHub returned HTTP {response.status_code} while checking repository."
        )


def is_safe_relative_path(root: Path, candidate: Path) -> bool:
    """Check that candidate is not a symlink (nor under one) and stays inside root."""
    try:
        rel = candidate.relative_to(root)
    except ValueError:
        return False

    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            return False

    try:
        resolved_root = root.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
        return resolved_candidate.is_relative_to(resolved_root)
    except OSError:
        return False


def mask_secrets(text: str) -> str:
    """Replace likely secrets/credentials with [REDACTED] before storage, logs, or LLM calls."""
    if not text:
        return text

    masked = _PRIVATE_KEY_RE.sub(f"-----BEGIN PRIVATE KEY-----\n{REDACTED}\n-----END PRIVATE KEY-----", text)
    for pattern in _KNOWN_TOKEN_PATTERNS:
        masked = pattern.sub(REDACTED, masked)
    masked = _AUTH_HEADER_RE.sub(rf"\1{REDACTED}", masked)
    masked = _URL_CREDENTIALS_RE.sub(rf"\1\2:{REDACTED}@", masked)
    masked = _DOCKERFILE_ENV_RE.sub(rf"\1\2{REDACTED}\2\4", masked)
    masked = _ASSIGNED_SECRET_LITERAL_RE.sub(rf"\1\2\3{REDACTED}\3", masked)
    masked = _QUOTED_KEY_SECRET_LITERAL_RE.sub(rf"\1\2\1\3\4{REDACTED}\4", masked)
    masked = _GRADLE_SECRET_RE.sub(rf"\1\2{REDACTED}\2", masked)
    masked = _XML_SECRET_TAG_RE.sub(rf"\1\3{REDACTED}\5", masked)
    masked = _YAML_UNQUOTED_SECRET_RE.sub(lambda m: f"{m.group(1)}{REDACTED}{m.group(3) or ''}", masked)
    masked = _PROPERTIES_UNQUOTED_SECRET_RE.sub(lambda m: f"{m.group(1)}{REDACTED}{m.group(3) or ''}", masked)
    masked = _ENV_SECRET_RE.sub(rf"\1{REDACTED}", masked)
    return masked


def redact_log_message(text: str, max_length: int = 500) -> str:
    """Mask secrets and cap message length for safe error storage/logging."""
    cleaned = mask_secrets(text).strip()
    if len(cleaned) > max_length:
        return cleaned[:max_length] + "..."
    return cleaned
