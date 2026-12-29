"""AST-based code chunking for Python and Java using tree-sitter (with full line coverage)."""

from dataclasses import dataclass

from tree_sitter import Language, Node, Parser
import tree_sitter_java as tsjava
import tree_sitter_python as tspython

_PY_LANGUAGE = Language(tspython.language())
_JAVA_LANGUAGE = Language(tsjava.language())

_JAVA_TYPE_NODES = {
    "class_declaration",
    "interface_declaration",
    "enum_declaration",
    "record_declaration",
}
_JAVA_MEMBER_NODES = {
    "method_declaration",
    "constructor_declaration",
}


@dataclass(frozen=True)
class RawCodeChunk:
    """A syntax-aware chunk before secret masking and embedding."""

    file_path: str
    language: str
    symbol_name: str | None
    symbol_kind: str  # 'class' | 'function' | 'method' | 'module_fallback' | 'document'
    start_line: int
    end_line: int
    content: str


@dataclass(frozen=True)
class _TypeSpan:
    """Line span of a class/interface/enum/record for attributing uncovered header/field lines."""

    start_line: int
    end_line: int
    symbol_name: str


def _node_name(node: Node) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return None
    return name_node.text.decode("utf-8", errors="replace")


def _split_long_chunk(
    file_path: str,
    language: str,
    symbol_name: str | None,
    symbol_kind: str,
    start_line: int,
    text: str,
    max_lines: int,
) -> list[RawCodeChunk]:
    """Split an oversized chunk into contiguous line windows preserving line numbers."""
    lines = text.splitlines()
    if not lines:
        return []
    if len(lines) <= max_lines:
        return [
            RawCodeChunk(
                file_path=file_path,
                language=language,
                symbol_name=symbol_name,
                symbol_kind=symbol_kind,
                start_line=start_line,
                end_line=start_line + len(lines) - 1,
                content=text,
            )
        ]

    chunks: list[RawCodeChunk] = []
    for offset in range(0, len(lines), max_lines):
        window = lines[offset : offset + max_lines]
        window_start = start_line + offset
        window_end = window_start + len(window) - 1
        chunks.append(
            RawCodeChunk(
                file_path=file_path,
                language=language,
                symbol_name=symbol_name,
                symbol_kind=symbol_kind,
                start_line=window_start,
                end_line=window_end,
                content="\n".join(window),
            )
        )
    return chunks


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    """Return 1-indexed inclusive slice of source lines."""
    return "\n".join(lines[start_line - 1 : end_line])


def _enclosing_type_name(line_no: int, type_spans: list[_TypeSpan]) -> str | None:
    """Return the innermost class/type name containing line_no, if any."""
    matches = [span for span in type_spans if span.start_line <= line_no <= span.end_line]
    if not matches:
        return None
    innermost = min(matches, key=lambda s: s.end_line - s.start_line)
    return innermost.symbol_name


def _fill_uncovered_lines(
    file_path: str,
    language: str,
    lines: list[str],
    chunks: list[RawCodeChunk],
    type_spans: list[_TypeSpan],
    max_lines: int,
) -> list[RawCodeChunk]:
    """Emit chunks for any non-blank lines not covered by AST symbol chunks."""
    covered: set[int] = set()
    for chunk in chunks:
        covered.update(range(chunk.start_line, chunk.end_line + 1))

    gap_chunks: list[RawCodeChunk] = []
    total_lines = len(lines)
    idx = 1
    while idx <= total_lines:
        if idx in covered:
            idx += 1
            continue

        owner = _enclosing_type_name(idx, type_spans)
        run_start = idx
        while idx <= total_lines and idx not in covered and _enclosing_type_name(idx, type_spans) == owner:
            idx += 1
        run_end = idx - 1

        # Trim leading/trailing blank lines so gap chunk ranges stay tight.
        while run_start <= run_end and not lines[run_start - 1].strip():
            run_start += 1
        while run_end >= run_start and not lines[run_end - 1].strip():
            run_end -= 1
        if run_start > run_end:
            continue

        symbol_kind = "class" if owner is not None else "module_fallback"
        gap_chunks.extend(
            _split_long_chunk(
                file_path=file_path,
                language=language,
                symbol_name=owner,
                symbol_kind=symbol_kind,
                start_line=run_start,
                text=_slice_lines(lines, run_start, run_end),
                max_lines=max_lines,
            )
        )

    combined = chunks + gap_chunks
    combined.sort(key=lambda c: (c.start_line, c.end_line))
    return combined


def _extract_python_chunks(
    root: Node,
    lines: list[str],
    file_path: str,
    max_lines: int,
) -> tuple[list[RawCodeChunk], list[_TypeSpan]]:
    """Extract Python functions, classes (when method-less), and class methods."""
    chunks: list[RawCodeChunk] = []
    type_spans: list[_TypeSpan] = []

    def _emit_class(class_node: Node, outer_node: Node, prefix: str = "") -> None:
        class_name = _node_name(class_node) or "AnonymousClass"
        qualified_class = f"{prefix}.{class_name}" if prefix else class_name
        type_spans.append(
            _TypeSpan(
                start_line=outer_node.start_point[0] + 1,
                end_line=outer_node.end_point[0] + 1,
                symbol_name=qualified_class,
            )
        )
        body = class_node.child_by_field_name("body")
        emitted_member = False

        if body is not None:
            for child in body.children:
                target = child
                outer = child
                if child.type == "decorated_definition":
                    definition = child.child_by_field_name("definition")
                    if definition is None:
                        continue
                    target = definition

                if target.type == "function_definition":
                    method_name = _node_name(target) or "anonymous"
                    start_line = outer.start_point[0] + 1
                    end_line = outer.end_point[0] + 1
                    chunks.extend(
                        _split_long_chunk(
                            file_path=file_path,
                            language="python",
                            symbol_name=f"{qualified_class}.{method_name}",
                            symbol_kind="method",
                            start_line=start_line,
                            text=_slice_lines(lines, start_line, end_line),
                            max_lines=max_lines,
                        )
                    )
                    emitted_member = True
                elif target.type == "class_definition":
                    _emit_class(target, outer, prefix=qualified_class)
                    emitted_member = True

        if not emitted_member:
            start_line = outer_node.start_point[0] + 1
            end_line = outer_node.end_point[0] + 1
            chunks.extend(
                _split_long_chunk(
                    file_path=file_path,
                    language="python",
                    symbol_name=qualified_class,
                    symbol_kind="class",
                    start_line=start_line,
                    text=_slice_lines(lines, start_line, end_line),
                    max_lines=max_lines,
                )
            )

    for child in root.children:
        target = child
        outer = child
        if child.type == "decorated_definition":
            definition = child.child_by_field_name("definition")
            if definition is None:
                continue
            target = definition

        if target.type == "function_definition":
            fn_name = _node_name(target) or "anonymous"
            start_line = outer.start_point[0] + 1
            end_line = outer.end_point[0] + 1
            chunks.extend(
                _split_long_chunk(
                    file_path=file_path,
                    language="python",
                    symbol_name=fn_name,
                    symbol_kind="function",
                    start_line=start_line,
                    text=_slice_lines(lines, start_line, end_line),
                    max_lines=max_lines,
                )
            )
        elif target.type == "class_definition":
            _emit_class(target, outer)

    return chunks, type_spans


def _extract_java_chunks(
    root: Node,
    lines: list[str],
    file_path: str,
    max_lines: int,
) -> tuple[list[RawCodeChunk], list[_TypeSpan]]:
    """Extract Java types (when method-less) and methods/constructors."""
    chunks: list[RawCodeChunk] = []
    type_spans: list[_TypeSpan] = []

    def _emit_type(type_node: Node, prefix: str = "") -> None:
        type_name = _node_name(type_node) or "AnonymousType"
        qualified = f"{prefix}.{type_name}" if prefix else type_name
        type_spans.append(
            _TypeSpan(
                start_line=type_node.start_point[0] + 1,
                end_line=type_node.end_point[0] + 1,
                symbol_name=qualified,
            )
        )
        body = type_node.child_by_field_name("body")
        emitted_member = False

        if body is not None:
            for child in body.children:
                if child.type in _JAVA_MEMBER_NODES:
                    member_name = _node_name(child) or type_name
                    start_line = child.start_point[0] + 1
                    end_line = child.end_point[0] + 1
                    chunks.extend(
                        _split_long_chunk(
                            file_path=file_path,
                            language="java",
                            symbol_name=f"{qualified}.{member_name}",
                            symbol_kind="method",
                            start_line=start_line,
                            text=_slice_lines(lines, start_line, end_line),
                            max_lines=max_lines,
                        )
                    )
                    emitted_member = True
                elif child.type in _JAVA_TYPE_NODES:
                    _emit_type(child, prefix=qualified)
                    emitted_member = True

        if not emitted_member:
            start_line = type_node.start_point[0] + 1
            end_line = type_node.end_point[0] + 1
            chunks.extend(
                _split_long_chunk(
                    file_path=file_path,
                    language="java",
                    symbol_name=qualified,
                    symbol_kind="class",
                    start_line=start_line,
                    text=_slice_lines(lines, start_line, end_line),
                    max_lines=max_lines,
                )
            )

    for child in root.children:
        if child.type in _JAVA_TYPE_NODES:
            _emit_type(child)

    return chunks, type_spans


def chunk_source_code(
    file_path: str,
    language: str,
    source_text: str,
    max_lines: int = 120,
) -> list[RawCodeChunk]:
    """Chunk Python/Java source by AST or docs/configs by line windows, preserving exact line numbers."""
    if not source_text.strip():
        return []

    if language in ("markdown", "config"):
        return _split_long_chunk(
            file_path=file_path,
            language=language,
            symbol_name=file_path,
            symbol_kind="document",
            start_line=1,
            text=source_text,
            max_lines=max_lines,
        )

    lines = source_text.splitlines()
    source_bytes = source_text.encode("utf-8", errors="replace")

    if language == "python":
        parser = Parser(_PY_LANGUAGE)
        tree = parser.parse(source_bytes)
        chunks, type_spans = _extract_python_chunks(tree.root_node, lines, file_path, max_lines)
    elif language == "java":
        parser = Parser(_JAVA_LANGUAGE)
        tree = parser.parse(source_bytes)
        chunks, type_spans = _extract_java_chunks(tree.root_node, lines, file_path, max_lines)
    else:
        raise ValueError(f"Unsupported language for chunking: {language!r}")

    if chunks:
        return _fill_uncovered_lines(file_path, language, lines, chunks, type_spans, max_lines)

    # Fallback for script-style files or files with no top-level class/function definitions.
    return _split_long_chunk(
        file_path=file_path,
        language=language,
        symbol_name=None,
        symbol_kind="module_fallback",
        start_line=1,
        text=source_text,
        max_lines=max_lines,
    )
