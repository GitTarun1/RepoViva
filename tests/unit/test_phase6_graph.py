"""Unit tests for Phase 6 AST call/inheritance edge extraction and target resolution."""

from app.indexing.chunker import chunk_source_code
from app.indexing.graph import StoredChunkRef, extract_code_edges, resolve_target_chunk_id


def test_python_extracts_call_and_inheritance_edges():
    source = """class BaseService:
    pass

def apply_discount(subtotal, percent):
    return subtotal * (1 - percent / 100)

def compute_tax(amount):
    return round(amount * 0.18, 2)

class InvoiceService(BaseService):
    def total(self, subtotal):
        discounted = apply_discount(subtotal, 10)
        return discounted + compute_tax(discounted)
"""
    chunks = chunk_source_code("billing.py", "python", source)
    edges = extract_code_edges("billing.py", "python", source, chunks)
    pairs = {(e.source_symbol_name, e.target_symbol, e.edge_kind) for e in edges}

    assert ("InvoiceService.total", "apply_discount", "calls") in pairs
    assert ("InvoiceService.total", "compute_tax", "calls") in pairs
    assert ("InvoiceService", "BaseService", "inherits") in pairs
    # Noisy builtin round() should be filtered out.
    assert not any(e.target_symbol == "round" for e in edges)


def test_java_extracts_method_calls_and_inheritance():
    source = """class BaseOrder {}

public class OrderService extends BaseOrder {
    public boolean isValid(int qty) {
        return qty > 0;
    }

    public String create(int qty) {
        if (!isValid(qty)) {
            throw new IllegalArgumentException("bad");
        }
        return "ORD";
    }
}
"""
    chunks = chunk_source_code("OrderService.java", "java", source)
    edges = extract_code_edges("OrderService.java", "java", source, chunks)
    pairs = {(e.source_symbol_name, e.target_symbol, e.edge_kind) for e in edges}

    assert ("OrderService.create", "isValid", "calls") in pairs
    assert ("OrderService", "BaseOrder", "inherits") in pairs


def test_resolve_target_chunk_id_prefers_same_file_and_skips_ambiguous():
    refs = [
        StoredChunkRef(chunk_id=1, file_path="a.py", start_line=1, symbol_name="helper"),
        StoredChunkRef(chunk_id=2, file_path="b.py", start_line=1, symbol_name="helper"),
        StoredChunkRef(chunk_id=3, file_path="c.py", start_line=1, symbol_name="Svc.unique_fn"),
    ]
    # Prefers same-file helper over other file.
    assert resolve_target_chunk_id("helper", "a.py", source_chunk_id=99, chunk_refs=refs) == 1
    # Ambiguous across two OTHER files -> None (don't guess!).
    assert resolve_target_chunk_id("helper", "z.py", source_chunk_id=99, chunk_refs=refs) is None
    # Unique trailing symbol match resolves cleanly.
    assert resolve_target_chunk_id("unique_fn", "z.py", source_chunk_id=99, chunk_refs=refs) == 3
    # Never self-loop.
    assert resolve_target_chunk_id("helper", "a.py", source_chunk_id=1, chunk_refs=refs) == 2
