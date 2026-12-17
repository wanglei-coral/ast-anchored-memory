"""基于 Tree-sitter 的 Python AST 符号提取、归一化哈希与 1-hop 调用图解析模块。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from .models import SymbolInfo

PY_LANGUAGE = Language(tspython.language())

_IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "build",
    "dist",
    ".mypy_cache",
}


def _create_parser() -> Parser:
    return Parser(PY_LANGUAGE)


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _is_docstring_node(node: Node, parent: Node | None, index_in_parent: int) -> bool:
    """判断节点是否为函数/类体首行的文档字符串（Docstring）。"""
    if parent is None or parent.type != "block":
        return False
    if node.type != "expression_statement":
        return False
    # 允许文档字符串前存在注释节点，因此检查它是否是 block 内第一个非 comment 语句
    first_non_comment_idx = 0
    for idx, child in enumerate(parent.children):
        if child.type != "comment":
            first_non_comment_idx = idx
            break
    if index_in_parent != first_non_comment_idx:
        return False
    if node.named_child_count == 1 and node.named_children[0].type == "string":
        return True
    return False


def normalize_ast_node(
    node: Node,
    source_bytes: bytes,
    *,
    ignore_docstring: bool = True,
    parent: Node | None = None,
    index_in_parent: int = 0,
) -> str:
    """递归生成剔除注释、空行排版和可选 Docstring 的规范化 AST 结构字符串。"""
    if node.type == "comment":
        return ""
    if ignore_docstring and _is_docstring_node(node, parent, index_in_parent):
        return ""

    if node.child_count == 0:
        text = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
        return f"({node.type}:{text})"

    parts: list[str] = []
    for idx, child in enumerate(node.children):
        child_repr = normalize_ast_node(
            child,
            source_bytes,
            ignore_docstring=ignore_docstring,
            parent=node,
            index_in_parent=idx,
        )
        if child_repr:
            parts.append(child_repr)
    return f"({node.type}[{''.join(parts)}])"


def _extract_calls_from_node(node: Node, source_bytes: bytes) -> list[str]:
    """提取函数/方法子树内部直接调用的函数或方法名（1-hop 调用集合）。"""
    calls: set[str] = set()
    stack = list(node.children)
    while stack:
        curr = stack.pop()
        # 不穿透到嵌套函数定义内部，保持局部 1-hop 精确性
        if curr.type in ("function_definition", "class_definition"):
            continue
        if curr.type == "call":
            func_node = curr.child_by_field_name("function")
            if func_node is not None:
                raw_callee = source_bytes[func_node.start_byte : func_node.end_byte].decode(
                    "utf-8", errors="replace"
                ).strip()
                if raw_callee:
                    calls.add(raw_callee)
                    # 如果是属性调用（如 self.validate_token 或 utils.check），同时记录末段方法名便于轻量图解析
                    if "." in raw_callee:
                        calls.add(raw_callee.split(".")[-1])
        stack.extend(curr.children)
    return sorted(calls)


def parse_python_symbols(
    code: str,
    file_path: str,
    *,
    ignore_docstring: bool = True,
) -> dict[str, SymbolInfo]:
    """解析单个 Python 源码文件，返回 `symbol_key -> SymbolInfo` 映射。"""
    posix_path = file_path.replace("\\", "/")
    source_bytes = code.encode("utf-8")
    parser = _create_parser()
    tree = parser.parse(source_bytes)
    symbols: dict[str, SymbolInfo] = {}

    def walk(node: Node, class_stack: list[str], func_stack: list[str]) -> None:
        if node.type == "class_definition":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                cls_name = source_bytes[name_node.start_byte : name_node.end_byte].decode(
                    "utf-8", errors="replace"
                )
                qualified = ".".join([*class_stack, cls_name])
                norm_str = normalize_ast_node(node, source_bytes, ignore_docstring=ignore_docstring)
                raw_slice = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
                info = SymbolInfo(
                    file_path=posix_path,
                    qualified_name=qualified,
                    symbol_type="class",
                    start_line=node.start_point.row + 1,
                    end_line=node.end_point.row + 1,
                    ast_hash=_sha256_short(norm_str),
                    raw_hash=_sha256_short(raw_slice),
                    calls=[],
                )
                symbols[info.symbol_key] = info
                body = node.child_by_field_name("body")
                if body is not None:
                    for child in body.children:
                        walk(child, [*class_stack, cls_name], func_stack)
                return

        if node.type == "function_definition":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                fn_name = source_bytes[name_node.start_byte : name_node.end_byte].decode(
                    "utf-8", errors="replace"
                )
                prefix = [*class_stack, *func_stack]
                qualified = ".".join([*prefix, fn_name])
                symbol_type = "method" if class_stack and not func_stack else "function"
                norm_str = normalize_ast_node(node, source_bytes, ignore_docstring=ignore_docstring)
                raw_slice = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
                calls = _extract_calls_from_node(node, source_bytes)
                info = SymbolInfo(
                    file_path=posix_path,
                    qualified_name=qualified,
                    symbol_type=symbol_type,
                    start_line=node.start_point.row + 1,
                    end_line=node.end_point.row + 1,
                    ast_hash=_sha256_short(norm_str),
                    raw_hash=_sha256_short(raw_slice),
                    calls=calls,
                )
                symbols[info.symbol_key] = info
                body = node.child_by_field_name("body")
                if body is not None:
                    for child in body.children:
                        walk(child, class_stack, [*func_stack, fn_name])
                return

        # 处理带装饰器的函数/类（decorated_definition）和其他容器节点
        for child in node.children:
            walk(child, class_stack, func_stack)

    walk(tree.root_node, [], [])
    return symbols


def build_repo_symbol_index(
    repo_root: str | Path,
    *,
    ignore_docstring: bool = True,
) -> dict[str, SymbolInfo]:
    """扫描整个仓库的 Python 文件并构建 `symbol_key -> SymbolInfo` 索引。"""
    root = Path(repo_root).resolve()
    index: dict[str, SymbolInfo] = {}
    for py_file in sorted(root.rglob("*.py")):
        rel_parts = py_file.relative_to(root).parts
        if any(part in _IGNORED_DIRS for part in rel_parts):
            continue
        rel_posix = "/".join(rel_parts)
        try:
            code = py_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            code = py_file.read_text(encoding="utf-8", errors="replace")
        index.update(parse_python_symbols(code, rel_posix, ignore_docstring=ignore_docstring))
    return index


def resolve_1hop_callees(
    symbol: SymbolInfo,
    repo_index: dict[str, SymbolInfo],
) -> dict[str, SymbolInfo]:
    """将符号体内的调用名解析为仓库内的 1-hop 被调用符号实体。"""
    resolved: dict[str, SymbolInfo] = {}
    enclosing_class = symbol.qualified_name.split(".")[0] if "." in symbol.qualified_name else ""

    # 预构建简单名到 symbol_key 列表的倒排映射以加速跨文件轻量匹配
    by_simple_name: dict[str, list[SymbolInfo]] = {}
    for info in repo_index.values():
        if info.symbol_type == "class":
            continue
        simple = info.qualified_name.split(".")[-1]
        by_simple_name.setdefault(simple, []).append(info)

    for call_expr in symbol.calls:
        # 1. 优先匹配同类方法：self.foo -> file::ClassName.foo
        if call_expr.startswith("self.") and enclosing_class:
            method_name = call_expr.split(".", 1)[1]
            candidate_key = f"{symbol.file_path}::{enclosing_class}.{method_name}"
            if candidate_key in repo_index and candidate_key != symbol.symbol_key:
                resolved[candidate_key] = repo_index[candidate_key]
                continue

        # 2. 匹配同文件顶级函数
        same_file_key = f"{symbol.file_path}::{call_expr}"
        if same_file_key in repo_index and same_file_key != symbol.symbol_key:
            resolved[same_file_key] = repo_index[same_file_key]
            continue

        # 3. 轻量跨文件符号匹配（例如调用工具模块中的 helper 函数）
        simple_target = call_expr.split(".")[-1]
        candidates = by_simple_name.get(simple_target, [])
        # 如果 call_expr 包含前缀（如 inventory.validate_inventory），优先按文件名/类名过滤
        if "." in call_expr and not call_expr.startswith("self."):
            prefix = call_expr.split(".")[0]
            filtered = [
                c
                for c in candidates
                if prefix in Path(c.file_path).stem or c.qualified_name.startswith(f"{prefix}.")
            ]
            if filtered:
                candidates = filtered

        for cand in candidates:
            if cand.symbol_key != symbol.symbol_key:
                resolved[cand.symbol_key] = cand

    return resolved


def resolve_khop_callees(
    symbol: SymbolInfo,
    repo_index: dict[str, SymbolInfo],
    *,
    max_hops: int = 1,
) -> dict[str, SymbolInfo]:
    """按给定跳数（0 / 1 / 2）做静态调用图 BFS 传播，返回可达被调用符号集合。"""
    if max_hops <= 0:
        return {}
    visited: dict[str, SymbolInfo] = {}
    frontier: list[SymbolInfo] = [symbol]
    seen_keys: set[str] = {symbol.symbol_key}

    for _ in range(max_hops):
        next_frontier: list[SymbolInfo] = []
        for curr in frontier:
            direct = resolve_1hop_callees(curr, repo_index)
            for k, sym in direct.items():
                if k not in seen_keys:
                    seen_keys.add(k)
                    visited[k] = sym
                    next_frontier.append(sym)
        frontier = next_frontier
        if not frontier:
            break
    return visited
