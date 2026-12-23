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
