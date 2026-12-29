"""Unit tests for tree-sitter AST chunking (Python and Java)."""

from app.indexing.chunker import chunk_source_code


def test_python_chunks_functions_decorated_methods_and_classes():
    source = """def top_func(x):
    return x + 1

@decorator
def decorated_fn():
    return "hi"

class AuthService:
    def login(self, user):
        return user is not None

    @staticmethod
    def hash_pw(pw):
        return pw

class EmptyConfig:
    DEBUG = True
"""
    chunks = chunk_source_code("auth.py", "python", source)
    by_name = {c.symbol_name: c for c in chunks}

    assert by_name["top_func"].symbol_kind == "function"
    assert by_name["top_func"].start_line == 1
    assert by_name["top_func"].end_line == 2

    assert by_name["decorated_fn"].symbol_kind == "function"
    assert by_name["decorated_fn"].start_line == 4  # includes @decorator

    assert by_name["AuthService.login"].symbol_kind == "method"
    assert by_name["AuthService.hash_pw"].symbol_kind == "method"
    assert "@staticmethod" in by_name["AuthService.hash_pw"].content

    assert by_name["EmptyConfig"].symbol_kind == "class"


def _assert_all_non_blank_lines_covered(source: str, chunks) -> None:
    """Verify every non-blank line is present in at least one chunk at its exact line number."""
    lines = source.splitlines()
    covered: dict[int, str] = {}
    for chunk in chunks:
        chunk_lines = chunk.content.splitlines()
        assert chunk.end_line - chunk.start_line + 1 == len(chunk_lines), (
            f"Chunk {chunk.symbol_name} line range {chunk.start_line}-{chunk.end_line} "
            f"does not match {len(chunk_lines)} content lines."
        )
        for offset, text in enumerate(chunk_lines):
            line_no = chunk.start_line + offset
            assert lines[line_no - 1] == text, (
                f"Line {line_no} content mismatch: expected {lines[line_no - 1]!r}, got {text!r}"
            )
            covered[line_no] = text

    for idx, text in enumerate(lines, start=1):
        if text.strip():
            assert idx in covered, f"Non-blank line {idx} was dropped: {text!r}"


def test_python_covers_imports_constants_class_headers_fields_and_module_code():
    source = """import os
from pathlib import Path

APP_NAME = "RepoViva"
MAX_RETRIES: int = 3

@dataclass
class UserConfig(BaseConfig):
    # class field comment
    role: str = "viewer"
    timeout: int = 30

    def is_admin(self) -> bool:
        return self.role == "admin"

DEFAULT_CONFIG = UserConfig()
"""
    chunks = chunk_source_code("config.py", "python", source)
    _assert_all_non_blank_lines_covered(source, chunks)
    # Ordered by start_line
    assert [c.start_line for c in chunks] == sorted(c.start_line for c in chunks)
    # Method still extracted cleanly
    assert any(c.symbol_name == "UserConfig.is_admin" and c.symbol_kind == "method" for c in chunks)


def test_java_covers_package_imports_annotations_headers_fields_and_static_blocks():
    source = """package com.repoviva.auth;

import java.util.Objects;

@Service
public class TokenService extends BaseService {
    private static final String ISSUER = "repoviva";
    private final int ttlSeconds;

    static {
        Objects.requireNonNull(ISSUER);
    }

    public TokenService(int ttlSeconds) {
        this.ttlSeconds = ttlSeconds;
    }

    public int getTtl() {
        return ttlSeconds;
    }
}
"""
    chunks = chunk_source_code("TokenService.java", "java", source)
    _assert_all_non_blank_lines_covered(source, chunks)
    assert [c.start_line for c in chunks] == sorted(c.start_line for c in chunks)
    assert any(c.symbol_name == "TokenService.getTtl" and c.symbol_kind == "method" for c in chunks)


def test_python_module_fallback_and_long_chunk_split():
    lines = [f"x_{i} = {i}" for i in range(1, 31)]
    chunks = chunk_source_code("script.py", "python", "\n".join(lines), max_lines=12)

    assert len(chunks) == 3
    assert all(c.symbol_kind == "module_fallback" for c in chunks)
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 12)
    assert (chunks[1].start_line, chunks[1].end_line) == (13, 24)
    assert (chunks[2].start_line, chunks[2].end_line) == (25, 30)


def test_java_chunks_constructors_methods_nested_and_enums():
    source = """public class OrderService {
    public OrderService() {}

    public int total(int a, int b) {
        return a + b;
    }

    public static class Helper {
        public String format(String s) {
            return s.trim();
        }
    }
}

enum Status {
    OPEN, CLOSED
}
"""
    chunks = chunk_source_code("OrderService.java", "java", source)
    by_name = {c.symbol_name: c for c in chunks}

    assert by_name["OrderService.OrderService"].symbol_kind == "method"
    assert by_name["OrderService.total"].symbol_kind == "method"
    assert by_name["OrderService.Helper.format"].symbol_kind == "method"
    assert by_name["Status"].symbol_kind == "class"


def test_markdown_and_config_chunking_preserves_lines():
    readme = "\n".join(f"# Section {i}" for i in range(1, 26))
    chunks = chunk_source_code("README.md", "markdown", readme, max_lines=10)
    assert len(chunks) == 3
    assert all(c.symbol_kind == "document" and c.language == "markdown" for c in chunks)
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 10)
    assert (chunks[2].start_line, chunks[2].end_line) == (21, 25)

    reqs = "fastapi==0.168.4\npydantic==2.14.4\n"
    cfg_chunks = chunk_source_code("requirements.txt", "config", reqs, max_lines=120)
    assert len(cfg_chunks) == 1
    assert cfg_chunks[0].symbol_kind == "document"
    assert cfg_chunks[0].symbol_name == "requirements.txt"
