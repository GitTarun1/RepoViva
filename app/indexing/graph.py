"""AST-based call and inheritance edge extraction for Python and Java using tree-sitter."""

from dataclasses import dataclass

from tree_sitter import Language, Node, Parser
import tree_sitter_java as tsjava
import tree_sitter_python as tspython

from app.indexing.chunker import RawCodeChunk

_PY_LANGUAGE = Language(tspython.language())
_JAVA_LANGUAGE = Language(tsjava.language())

_NOISY_CALLEES = frozenset(
    {
        # Common Python builtins that drown real intra-repo call edges.
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "getattr",
        "hasattr", "int", "isinstance", "len", "list", "max", "min", "open",
        "print", "range", "repr", "round", "set", "setattr", "sorted", "str",
        "sum", "super", "tuple", "type", "zip",
        # Common Java boilerplate methods.
        "equals", "toString", "hashCode", "getClass",
    }
)


@dataclass(frozen=True)
class ExtractedEdge:
    """A single call or inheritance relationship extracted from one source chunk."""

    source_file_path: str
    source_start_line: int
    source_symbol_name: str | None
    target_symbol: str
    edge_kind: str  # 'calls' | 'inherits'
    line_number: int


@dataclass(frozen=True)
class StoredChunkRef:
    """Lightweight reference to a persisted code_chunks row for edge resolution."""

    chunk_id: int
    file_path: str
    start_line: int
    symbol_name: str | None


def _last_identifier(expr_text: str) -> str | None:
    """Extract the trailing callable name from expressions like self.foo or obj.bar."""
    cleaned = expr_text.strip()
    if not cleaned:
        return None
    tail = cleaned.rsplit(".", maxsplit=1)[-1].strip()
    if not tail or not tail.isidentifier() or tail in _NOISY_CALLEES:
        return None
    return tail


def _find_enclosing_chunk(
    chunks: list[RawCodeChunk],
    line_number: int,
) -> RawCodeChunk | None:
    """Return the narrowest chunk containing line_number."""
    matches = [c for c in chunks if c.start_line <= line_number <= c.end_line]
    if not matches:
        return None
    return min(matches, key=lambda c: (c.end_line - c.start_line, c.start_line))


def _walk(node: Node):
    yield node
    for child in node.children:
        yield from _walk(child)


def _extract_python_edges(
    root: Node,
    file_path: str,
    chunks: list[RawCodeChunk],
) -> list[ExtractedEdge]:
    edges: list[ExtractedEdge] = []
    seen: set[tuple[str, int, str, str, int]] = set()

    for node in _walk(root):
        line_no = node.start_point[0] + 1
        target_name: str | None = None
        edge_kind: str | None = None

        if node.type == "call":
            fn_node = node.child_by_field_name("function")
            if fn_node is not None:
                target_name = _last_identifier(fn_node.text.decode("utf-8", errors="replace"))
                edge_kind = "calls"
        elif node.type == "class_definition":
            supers = node.child_by_field_name("superclasses")
            if supers is not None:
                for arg in supers.named_children:
                    if arg.type in ("identifier", "attribute"):
                        base_name = _last_identifier(arg.text.decode("utf-8", errors="replace"))
                        if base_name:
                            src = _find_enclosing_chunk(chunks, line_no)
                            if src is not None:
                                key = (file_path, src.start_line, base_name, "inherits", line_no)
                                if key not in seen:
                                    seen.add(key)
                                    edges.append(
                                        ExtractedEdge(
                                            source_file_path=file_path,
                                            source_start_line=src.start_line,
                                            source_symbol_name=src.symbol_name,
                                            target_symbol=base_name,
                                            edge_kind="inherits",
                                            line_number=line_no,
                                        )
                                    )

        if target_name and edge_kind:
            src = _find_enclosing_chunk(chunks, line_no)
            if src is None:
                continue
            # Avoid noisy direct self-name match on class definition header.
            if src.symbol_name and target_name == src.symbol_name.rsplit(".", maxsplit=1)[-1]:
                continue
            key = (file_path, src.start_line, target_name, edge_kind, line_no)
            if key not in seen:
                seen.add(key)
                edges.append(
                    ExtractedEdge(
                        source_file_path=file_path,
                        source_start_line=src.start_line,
                        source_symbol_name=src.symbol_name,
                        target_symbol=target_name,
                        edge_kind=edge_kind,
                        line_number=line_no,
                    )
                )

    return edges


def _extract_java_edges(
    root: Node,
    file_path: str,
    chunks: list[RawCodeChunk],
) -> list[ExtractedEdge]:
    edges: list[ExtractedEdge] = []
    seen: set[tuple[str, int, str, str, int]] = set()

    for node in _walk(root):
        line_no = node.start_point[0] + 1
        target_name: str | None = None
        edge_kind: str | None = None

        if node.type == "method_invocation":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                target_name = _last_identifier(name_node.text.decode("utf-8", errors="replace"))
                edge_kind = "calls"
        elif node.type == "object_creation_expression":
            type_node = node.child_by_field_name("type")
            if type_node is not None:
                raw_type = type_node.text.decode("utf-8", errors="replace").split("<", maxsplit=1)[0]
                target_name = _last_identifier(raw_type)
                edge_kind = "calls"
        elif node.type == "superclass":
            for child in node.named_children:
                raw_type = child.text.decode("utf-8", errors="replace").split("<", maxsplit=1)[0]
                base_name = _last_identifier(raw_type)
                if base_name:
                    src = _find_enclosing_chunk(chunks, line_no)
                    if src is not None:
                        key = (file_path, src.start_line, base_name, "inherits", line_no)
                        if key not in seen:
                            seen.add(key)
                            edges.append(
                                ExtractedEdge(
                                    source_file_path=file_path,
                                    source_start_line=src.start_line,
                                    source_symbol_name=src.symbol_name,
                                    target_symbol=base_name,
                                    edge_kind="inherits",
                                    line_number=line_no,
                                )
                            )

        if target_name and edge_kind:
            src = _find_enclosing_chunk(chunks, line_no)
            if src is None:
                continue
            key = (file_path, src.start_line, target_name, edge_kind, line_no)
            if key not in seen:
                seen.add(key)
                edges.append(
                    ExtractedEdge(
                        source_file_path=file_path,
                        source_start_line=src.start_line,
                        source_symbol_name=src.symbol_name,
                        target_symbol=target_name,
                        edge_kind=edge_kind,
                        line_number=line_no,
                    )
                )

    return edges


def extract_code_edges(
    file_path: str,
    language: str,
    source_text: str,
    chunks: list[RawCodeChunk],
) -> list[ExtractedEdge]:
    """Extract call and inheritance edges for one Python or Java source file."""
    if not source_text.strip() or not chunks:
        return []

    source_bytes = source_text.encode("utf-8", errors="replace")
    if language == "python":
        tree = Parser(_PY_LANGUAGE).parse(source_bytes)
        return _extract_python_edges(tree.root_node, file_path, chunks)
    if language == "java":
        tree = Parser(_JAVA_LANGUAGE).parse(source_bytes)
        return _extract_java_edges(tree.root_node, file_path, chunks)
    return []


def resolve_target_chunk_id(
    target_symbol: str,
    source_file_path: str,
    source_chunk_id: int,
    chunk_refs: list[StoredChunkRef],
) -> int | None:
    """Resolve target_symbol to one chunk_id (preferring exact/same-file matches)."""
    exact_same_file: list[int] = []
    exact_other: list[int] = []
    short_same_file: list[int] = []
    short_other: list[int] = []

    for ref in chunk_refs:
        if ref.chunk_id == source_chunk_id or not ref.symbol_name:
            continue
        short_name = ref.symbol_name.rsplit(".", maxsplit=1)[-1]
        if ref.symbol_name == target_symbol:
            if ref.file_path == source_file_path:
                exact_same_file.append(ref.chunk_id)
            else:
                exact_other.append(ref.chunk_id)
        elif short_name == target_symbol:
            if ref.file_path == source_file_path:
                short_same_file.append(ref.chunk_id)
            else:
                short_other.append(ref.chunk_id)

    for bucket in (exact_same_file, short_same_file, exact_other, short_other):
        if len(bucket) == 1:
            return bucket[0]
        if len(bucket) > 1:
            # Prefer deterministic earliest match only when all candidates are in the same file.
            if bucket is exact_same_file or bucket is short_same_file:
                return bucket[0]
            return None
    return None
