"""基于 git diff 与 1-hop 静态调用图的零 LLM 过期传播检测模块。"""

from __future__ import annotations

import hashlib
import re
import subprocess
import time
from pathlib import Path

from .ast_anchor import build_repo_symbol_index, resolve_1hop_callees, resolve_khop_callees
from .models import (
    ChangeHitType,
    MemoryItem,
    MemoryStatus,
    StalenessFinding,
    StalenessReport,
    SymbolAnchor,
    SymbolInfo,
    utc_now_iso,
)

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _run_git(repo_path: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout


def _file_raw_hash(file_path: Path) -> str:
    if not file_path.exists():
        return ""
    data = file_path.read_bytes()
    return hashlib.sha256(data).hexdigest()[:16]


class GitChangeTracker:
    """毫秒级本地静态变更影响分析器（Zero-LLM Staleness Propagation）。"""

    def __init__(self, repo_path: str | Path, *, ignore_docstring: bool = True) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.ignore_docstring = ignore_docstring

    def is_git_repo(self) -> bool:
        """判断目标路径是否位于有效 Git 仓库内。"""
        try:
            out = _run_git(self.repo_path, ["rev-parse", "--is-inside-work-tree"]).strip().lower()
            return out == "true"
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            return False

    def get_head_commit(self) -> str:
        """获取当前仓库 HEAD 的短 SHA；非 Git 仓库或空仓库时返回空字符串。"""
        try:
            return _run_git(self.repo_path, ["rev-parse", "--short", "HEAD"]).strip()
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            return ""

    def _parse_name_status(self, out: str) -> dict[str, str]:
        changed: dict[str, str] = {}
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            status = parts[0]
            if status.startswith("R") and len(parts) >= 3:
                changed[parts[1].replace("\\", "/")] = "D"
                changed[parts[2].replace("\\", "/")] = "A"
            elif len(parts) >= 2:
                changed[parts[1].replace("\\", "/")] = status[0]
        return changed

    def get_changed_files(
        self,
        from_commit: str,
        to_commit: str = "HEAD",
        *,
        include_working_tree: bool = True,
    ) -> dict[str, str]:
        """返回自 from_commit 以来发生变更的文件及状态（A/M/D/R）。

        默认当 to_commit == 'HEAD' 且 include_working_tree=True 时，去掉 '..HEAD' 直接执行
        `git diff --name-status <from_commit>`，同时覆盖已提交历史与本地未提交（暂存/未暂存）修改。
        """
        if not from_commit:
            return {}
        if to_commit == "HEAD" and include_working_tree:
            args = ["diff", "--name-status", from_commit]
        else:
            if from_commit == to_commit:
                return {}
            args = ["diff", "--name-status", f"{from_commit}..{to_commit}"]
        out = _run_git(self.repo_path, args)
        return self._parse_name_status(out)

    def _get_diff_files_or_none(self, from_commit: str, to_commit: str = "HEAD") -> dict[str, str] | None:
        """获取变更文件集合；非 Git 仓库或 commit 不可用时返回 None 以回退至 raw_hash 预筛模式。"""
        if not from_commit:
            return None
        try:
            return self.get_changed_files(from_commit, to_commit, include_working_tree=(to_commit == "HEAD"))
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            return None

    def get_changed_lines(
        self,
        from_commit: str,
        to_commit: str = "HEAD",
        *,
        include_working_tree: bool = True,
    ) -> dict[str, set[int]]:
        """解析 git diff 变更涉及的新文件行号集合（默认兼容本地工作区未提交修改）。"""
        if not from_commit:
            return {}
        if to_commit == "HEAD" and include_working_tree:
            args = ["diff", "--unified=0", from_commit]
        else:
            if from_commit == to_commit:
                return {}
            args = ["diff", "--unified=0", f"{from_commit}..{to_commit}"]
        out = _run_git(self.repo_path, args)
        changed_lines: dict[str, set[int]] = {}
        current_file: str | None = None
        for line in out.splitlines():
            if line.startswith("+++ b/"):
                current_file = line[6:].strip().replace("\\", "/")
                changed_lines.setdefault(current_file, set())
            elif line.startswith("@@") and current_file is not None:
                m = _HUNK_RE.match(line)
                if m:
                    start = int(m.group(1))
                    count = int(m.group(2)) if m.group(2) is not None else 1
                    if count == 0:
                        changed_lines[current_file].add(start)
                    else:
                        for ln in range(start, start + count):
                            changed_lines[current_file].add(ln)
        return changed_lines

    def create_anchor(
        self,
        file_path: str,
        qualified_name: str,
        repo_index: dict[str, SymbolInfo] | None = None,
        *,
        max_hops: int = 1,
    ) -> SymbolAnchor:
        """为指定代码符号创建带 raw_hash、AST 归一化哈希与 k-hop（默认 1-hop）依赖快照的锚点。"""
        idx = repo_index if repo_index is not None else build_repo_symbol_index(
            self.repo_path, ignore_docstring=self.ignore_docstring
        )
        posix_path = file_path.replace("\\", "/")
        key = f"{posix_path}::{qualified_name}"
        if key not in idx:
            raise KeyError(f"在仓库中未找到目标代码符号: {key}")
        sym = idx[key]
        callees = resolve_khop_callees(sym, idx, max_hops=max_hops)
        return SymbolAnchor(
            file_path=sym.file_path,
            qualified_name=sym.qualified_name,
            ast_hash=sym.ast_hash,
            raw_hash=_file_raw_hash(self.repo_path / sym.file_path),
            start_line=sym.start_line,
            end_line=sym.end_line,
            direct_callees=sorted(callees.keys()),
            callee_hashes={k: v.ast_hash for k, v in sorted(callees.items())},
            callee_raw_hashes={
                k: _file_raw_hash(self.repo_path / v.file_path) for k, v in sorted(callees.items())
            },
        )

    def check_staleness(
        self,
        memories: list[MemoryItem],
        *,
        to_commit: str = "HEAD",
        enable_ast_norm: bool = True,
        enable_1hop: bool = True,
        enable_soft_demotion: bool = True,
    ) -> StalenessReport:
        """执行确定性静态过期检测（工作区实时 Diff + 无 Git 兜底 + raw_hash 零解析快速路径 + 懒加载 Tree-sitter）。"""
        t0 = time.perf_counter()
        git_available = self.is_git_repo()
        resolved_head = self.get_head_commit() if (git_available and to_commit == "HEAD") else (to_commit if git_available else "")

        # 按记忆记录的 commit_sha 缓存 git diff（None 表示非 Git 仓库或无基准 SHA，回退到 raw_hash 预筛）
        diff_cache: dict[str, dict[str, str] | None] = {}
        all_changed_files: set[str] = set()
        # 字节级文件指纹缓存：字节一致时直接短路跳过 Tree-sitter 解析
        raw_hash_cache: dict[str, str] = {}
        # 增量文件级解析缓存：仅对确实变动且 raw_hash 失配的锚定/1-hop 文件运行 Tree-sitter
        parsed_file_cache: dict[str, dict[str, SymbolInfo]] = {}

        def _get_raw_hash(rel_posix: str) -> str:
            if rel_posix not in raw_hash_cache:
                raw_hash_cache[rel_posix] = _file_raw_hash(self.repo_path / rel_posix)
            return raw_hash_cache[rel_posix]

        def _get_file_symbols(rel_posix: str) -> dict[str, SymbolInfo]:
            if rel_posix not in parsed_file_cache:
                abs_p = self.repo_path / rel_posix
                if abs_p.exists():
                    from .ast_anchor import parse_python_symbols

                    code = abs_p.read_text(encoding="utf-8", errors="replace")
                    parsed_file_cache[rel_posix] = parse_python_symbols(
                        code, rel_posix, ignore_docstring=self.ignore_docstring
                    )
                else:
                    parsed_file_cache[rel_posix] = {}
            return parsed_file_cache[rel_posix]

        findings: list[StalenessFinding] = []
        direct_hits = 0
        indirect_hits = 0
        unchanged_count = 0

        earliest_commit = ""
        for mem in memories:
            # 仅对 VERIFIED 状态执行增量过期检测（已处于 SUSPECT 或 OBSOLETE 的条目不重复计数）
            if mem.status != MemoryStatus.VERIFIED:
                continue
            from_sha = mem.commit_sha
            if from_sha and not earliest_commit:
                earliest_commit = from_sha

            if from_sha not in diff_cache:
                diff_cache[from_sha] = (
                    self._get_diff_files_or_none(from_sha, to_commit) if (git_available and from_sha) else None
                )
            changed_files = diff_cache[from_sha]
            if changed_files:
                all_changed_files.update(changed_files.keys())

            prev_status = mem.status
            hit_type = ChangeHitType.NONE
            affected_symbols: list[str] = []
            reasons: list[str] = []

            for anchor in mem.anchors:
                file_abs = self.repo_path / anchor.file_path
                # 1. 文件级存在性检查
                if not file_abs.exists():
                    hit_type = ChangeHitType.FILE_DELETED
                    affected_symbols.append(anchor.symbol_key)
                    reasons.append(f"锚定文件已删除: {anchor.file_path}")
                    continue

                curr_file_hash = _get_raw_hash(anchor.file_path)

                # 消融模式 w/o AST-Norm：退化为文件路径/内容哈希匹配
                if not enable_ast_norm:
                    if (changed_files is not None and anchor.file_path in changed_files) or (
                        anchor.raw_hash and curr_file_hash != anchor.raw_hash
                    ):
                        hit_type = ChangeHitType.DIRECT_HIT
                        affected_symbols.append(anchor.symbol_key)
                        reasons.append(f"文件级哈希/变更触发(w/o AST-Norm): {anchor.file_path}")
                        continue

                # 2. 符号级直接比对（Direct Hit）：先用 git diff / raw_hash 零解析预筛，仅失配时运行 Tree-sitter
                need_direct_check = (changed_files is None) or (anchor.file_path in changed_files)
                if need_direct_check and not (anchor.raw_hash and curr_file_hash == anchor.raw_hash):
                    file_syms = _get_file_symbols(anchor.file_path)
                    curr_sym = file_syms.get(anchor.symbol_key)
                    if curr_sym is None:
                        hit_type = ChangeHitType.SYMBOL_DELETED
                        affected_symbols.append(anchor.symbol_key)
                        reasons.append(f"锚定符号已删除或重命名: {anchor.symbol_key}")
                        continue

                    if curr_sym.ast_hash != anchor.ast_hash:
                        hit_type = ChangeHitType.DIRECT_HIT
                        affected_symbols.append(anchor.symbol_key)
                        reasons.append(
                            f"锚定符号 AST 逻辑发生变更: {anchor.symbol_key} "
                            f"({anchor.ast_hash[:8]} -> {curr_sym.ast_hash[:8]})"
                        )
                        continue

                # 3. 1-hop 静态调用图传播（Indirect Hit）：同样执行存在性 → raw_hash 预筛 → Tree-sitter 精判
                if enable_1hop and anchor.callee_hashes:
                    for callee_key, old_callee_hash in anchor.callee_hashes.items():
                        callee_file = callee_key.split("::", 1)[0]
                        callee_abs = self.repo_path / callee_file
                        if not callee_abs.exists():
                            if hit_type == ChangeHitType.NONE:
                                hit_type = ChangeHitType.INDIRECT_1HOP_HIT
                            affected_symbols.append(callee_key)
                            reasons.append(f"1-hop 被调用依赖文件已删除: {callee_file}")
                            continue

                        if changed_files is not None and callee_file not in changed_files:
                            continue

                        old_callee_raw = anchor.callee_raw_hashes.get(callee_key, "")
                        if old_callee_raw and _get_raw_hash(callee_file) == old_callee_raw:
                            continue

                        callee_syms = _get_file_symbols(callee_file)
                        curr_callee = callee_syms.get(callee_key)
                        if curr_callee is None:
                            if hit_type == ChangeHitType.NONE:
                                hit_type = ChangeHitType.INDIRECT_1HOP_HIT
                            affected_symbols.append(callee_key)
                            reasons.append(f"1-hop 被调用依赖符号已删除: {callee_key}")
                        elif curr_callee.ast_hash != old_callee_hash:
                            if hit_type == ChangeHitType.NONE:
                                hit_type = ChangeHitType.INDIRECT_1HOP_HIT
                            affected_symbols.append(callee_key)
                            reasons.append(
                                f"1-hop 被调用依赖发生逻辑变更: {callee_key} "
                                f"({old_callee_hash[:8]} -> {curr_callee.ast_hash[:8]})"
                            )

            if hit_type != ChangeHitType.NONE:
                new_status = MemoryStatus.SUSPECT if enable_soft_demotion else MemoryStatus.OBSOLETE
                mem.status = new_status
                mem.hit_type = hit_type
                mem.stale_reason = "; ".join(reasons)
                mem.updated_at = utc_now_iso()
                if hit_type == ChangeHitType.INDIRECT_1HOP_HIT:
                    indirect_hits += 1
                else:
                    direct_hits += 1
                findings.append(
                    StalenessFinding(
                        memory_id=mem.memory_id,
                        previous_status=prev_status,
                        new_status=new_status,
                        hit_type=hit_type,
                        affected_symbols=affected_symbols,
                        reason=mem.stale_reason,
                    )
                )
            else:
                unchanged_count += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return StalenessReport(
            from_commit=earliest_commit,
            to_commit=resolved_head,
            elapsed_ms=round(elapsed_ms, 3),
            changed_files=sorted(all_changed_files),
            findings=findings,
            direct_hits=direct_hits,
            indirect_hits=indirect_hits,
            unchanged_count=unchanged_count,
            llm_calls=0,
            llm_tokens_used=0,
        )
