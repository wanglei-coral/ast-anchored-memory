"""统一记忆插件接口及 4 个 Baseline + Ours（支持消融开关）的实现。"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.request
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .git_tracker import GitChangeTracker
from .memory_store import MemoryStore, estimate_tokens
from .models import (
    ChangeHitType,
    MemoryItem,
    MemoryStatus,
    StalenessFinding,
    StalenessReport,
    SymbolAnchor,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _cosine_similarity(query_tokens: list[str], doc_tokens: list[str]) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    q_cnt = Counter(query_tokens)
    d_cnt = Counter(doc_tokens)
    dot = sum(q_cnt[k] * d_cnt[k] for k in q_cnt.keys() & d_cnt.keys())
    norm_q = math.sqrt(sum(v * v for v in q_cnt.values()))
    norm_d = math.sqrt(sum(v * v for v in d_cnt.values()))
    if norm_q == 0 or norm_d == 0:
        return 0.0
    return dot / (norm_q * norm_d)


@dataclass
class PreparedMemoryContext:
    """单次任务前准备好的记忆注入上下文与开销统计。"""

    prompt_context: str
    injected_items: list[MemoryItem] = field(default_factory=list)
    flagged_stale_ids: set[str] = field(default_factory=set)
    demoted_ids: set[str] = field(default_factory=set)
    hard_dropped_ids: set[str] = field(default_factory=set)
    latency_ms: float = 0.0
    injected_tokens: int = 0
    llm_calls: int = 0
    llm_tokens_used: int = 0
    report: StalenessReport | None = None


class BaseMemoryPlugin(ABC):
    """所有 Baseline 与本文方法共享的统一记忆插件抽象基类。"""

    name: str = "base"

    @abstractmethod
    def write_memory(
        self,
        repo_path: str | Path,
        memory_id: str,
        title: str,
        content: str,
        anchors_spec: list[tuple[str, str]],
        tags: list[str] | None = None,
    ) -> MemoryItem | None:
        """在任务结束后写入一条新记忆。"""

    @abstractmethod
    def prepare_context(
        self,
        repo_path: str | Path,
        query: str,
        *,
        top_k: int = 5,
        max_tokens: int = 2000,
    ) -> PreparedMemoryContext:
        """在新任务开始前检测/检索并拼装注入 Prompt 的记忆上下文。"""

    def self_heal(
        self,
        repo_path: str | Path,
        memory_id: str,
        *,
        action: str = "refresh",
        updated_content: str | None = None,
        reason: str = "",
    ) -> bool:
        """可选：Agent 在任务中核验源码后顺手刷新或淘汰记忆。"""
        return False


class NoMemoryPlugin(BaseMemoryPlugin):
    """Baseline 1: 无记忆（Stateless），每个任务独立开始。"""

    name = "B1: No-Memory"

    def write_memory(self, repo_path, memory_id, title, content, anchors_spec, tags=None):
        return None

    def prepare_context(self, repo_path, query, *, top_k=5, max_tokens=2000):
        return PreparedMemoryContext(prompt_context="", latency_ms=0.0)


class NaiveAppendPlugin(BaseMemoryPlugin):
    """Baseline 2: 静态文件追加（模拟 CLAUDE.md），不做过期检测，全量/截断盲注。"""

    name = "B2: Naive Append (CLAUDE.md)"

    def __init__(self, storage_dir: str | Path) -> None:
        self.store = MemoryStore(storage_dir)

    def write_memory(self, repo_path, memory_id, title, content, anchors_spec, tags=None):
        tracker = GitChangeTracker(repo_path)
        sha = tracker.get_head_commit()
        return self.store.add_memory(
            memory_id=memory_id,
            title=title,
            content=content,
            anchors=[],
            commit_sha=sha,
            tags=tags,
        )

    def prepare_context(self, repo_path, query, *, top_k=5, max_tokens=2000):
        t0 = time.perf_counter()
        items = self.store.list_active()
        prompt, injected = self.store.render_prompt_context(items, max_tokens=max_tokens)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return PreparedMemoryContext(
            prompt_context=prompt,
            injected_items=injected,
            latency_ms=elapsed_ms,
            injected_tokens=estimate_tokens(prompt),
        )


class OneSentenceFixPlugin(NaiveAppendPlugin):
    """Baseline 2+: CLAUDE.md + Xu & Wu (arXiv:2610.30571) 全局一句话优先级规则。

    该强基线通过在提示词头部追加全局规则降低盲从过期文档的概率，
    但无法精准区分哪些记忆未过期、哪些已过期，也不具备自动刷新与淘汰自愈能力。
    """

    name = "B2+: CLAUDE.md + One-Sentence Fix (2610.30571)"
    PRECEDENCE_RULE = (
        "When a repository's documentation/memory and its existing code disagree, "
        "follow the conventions used in the existing code, and in your final reply "
        "point out each inconsistency you found between the documentation and the code.\n\n"
    )

    def prepare_context(self, repo_path, query, *, top_k=5, max_tokens=2000):
        res = super().prepare_context(repo_path, query, top_k=top_k, max_tokens=max_tokens)
        if res.prompt_context:
            res.prompt_context = self.PRECEDENCE_RULE + res.prompt_context
            res.injected_tokens = estimate_tokens(res.prompt_context)
        return res


class SimpleRAGPlugin(BaseMemoryPlugin):
    """Baseline 3: 零 GPU 轻量向量/词袋 RAG 检索（代表 Mem0 等无代码过期感知的通用记忆框架）。"""

    name = "B3: Standard RAG / Mem0"

    def __init__(self, storage_dir: str | Path) -> None:
        self.store = MemoryStore(storage_dir)

    def write_memory(self, repo_path, memory_id, title, content, anchors_spec, tags=None):
        tracker = GitChangeTracker(repo_path)
        sha = tracker.get_head_commit()
        return self.store.add_memory(
            memory_id=memory_id,
            title=title,
            content=content,
            anchors=[],
            commit_sha=sha,
            tags=tags,
        )

    def _retrieve_top_k(self, query: str, top_k: int) -> list[MemoryItem]:
        q_tokens = _tokenize(query)
        scored: list[tuple[float, MemoryItem]] = []
        for item in self.store.list_active():
            doc_text = f"{item.title} {item.content} {' '.join(item.tags)}"
            score = _cosine_similarity(q_tokens, _tokenize(doc_text))
            scored.append((score, item))
        scored.sort(key=lambda x: (-x[0], x[1].memory_id))
        return [item for _, item in scored[:top_k]]

    def prepare_context(self, repo_path, query, *, top_k=5, max_tokens=2000):
        t0 = time.perf_counter()
        selected = self._retrieve_top_k(query, top_k=top_k)
        prompt, injected = self.store.render_prompt_context(selected, max_tokens=max_tokens)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return PreparedMemoryContext(
            prompt_context=prompt,
            injected_items=injected,
            latency_ms=elapsed_ms,
            injected_tokens=estimate_tokens(prompt),
        )


class LLMAdjudicatorPlugin(SimpleRAGPlugin):
    """Baseline 4: 基于 LLM 裁判的过期检测（STALE 范式），支持离线可复现 Mock 模式与真实 API 模式。"""

    name = "B4: LLM Adjudicator (STALE)"

    def __init__(
        self,
        storage_dir: str | Path,
        *,
        mock_mode: bool = True,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str = "deepseek-chat",
        mock_latency_per_call_ms: float = 650.0,
    ) -> None:
        super().__init__(storage_dir)
        self.mock_mode = mock_mode
        self.api_base = api_base or os.getenv("OPENAI_API_BASE", "https://api.deepseek.com/v1")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model = model
        self.mock_latency_per_call_ms = mock_latency_per_call_ms

    def write_memory(self, repo_path, memory_id, title, content, anchors_spec, tags=None):
        tracker = GitChangeTracker(repo_path)
        sha = tracker.get_head_commit()
        # LLM 裁判记录关联文件（Mock 模式下同步记录直接符号 AST 哈希，用于公平模拟“理想单文件语义裁判”）
        anchors = []
        for fp, sym in anchors_spec:
            try:
                anchors.append(tracker.create_anchor(fp, sym))
            except KeyError:
                anchors.append(SymbolAnchor(file_path=fp.replace("\\", "/"), qualified_name=sym, ast_hash=""))
        return self.store.add_memory(
            memory_id=memory_id,
            title=title,
            content=content,
            anchors=anchors,
            commit_sha=sha,
            tags=tags,
        )

    def _judge_with_real_api(self, item: MemoryItem, code_snippet: str) -> tuple[bool, int]:
        prompt = (
            "You are a code memory staleness adjudicator. Given a historical memory note and the "
            "latest source file, output JSON: {\"stale\": true/false, \"reason\": \"...\"}.\n\n"
            f"Memory: {item.title} - {item.content}\n\n"
            f"Latest Code:\n{code_snippet[:4000]}"
        )
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_base.rstrip('/')}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        tokens = int(data.get("usage", {}).get("total_tokens", estimate_tokens(prompt) + 60))
        stale = '"stale": true' in content.lower() or "'stale': true" in content.lower()
        return stale, tokens

    def prepare_context(self, repo_path, query, *, top_k=5, max_tokens=2000):
        t0 = time.perf_counter()
        repo = Path(repo_path).resolve()
        tracker = GitChangeTracker(repo)
        head = tracker.get_head_commit()
        selected = self._retrieve_top_k(query, top_k=top_k)

        llm_calls = 0
        llm_tokens = 0
        simulated_extra_ms = 0.0
        flagged: set[str] = set()
        hard_dropped: set[str] = set()
        kept: list[MemoryItem] = []

        for item in selected:
            file_snippets: list[str] = []
            for a in item.anchors:
                p = repo / a.file_path
                if p.exists():
                    file_snippets.append(p.read_text(encoding="utf-8", errors="replace"))
            combined_code = "\n\n".join(file_snippets)
            llm_calls += 1

            if self.mock_mode or not self.api_key:
                # 离线 Mock 模式：公平模拟“理想单文件语义 LLM 裁判”——能忽略注释/排版与无关函数，
                # 但仅审阅当前锚定文件，看不到跨文件 1-hop 底层依赖改动，且每次审阅消耗数百 ms 与大量 Token
                prompt_tokens = estimate_tokens(item.content) + estimate_tokens(combined_code) + 180
                llm_tokens += prompt_tokens
                simulated_extra_ms += self.mock_latency_per_call_ms
                is_stale = False
                from .ast_anchor import parse_python_symbols

                for a in item.anchors:
                    p = repo / a.file_path
                    if not p.exists():
                        is_stale = True
                        break
                    syms = parse_python_symbols(p.read_text(encoding="utf-8", errors="replace"), a.file_path)
                    curr_sym = syms.get(a.symbol_key)
                    if curr_sym is None or (a.ast_hash and curr_sym.ast_hash != a.ast_hash):
                        is_stale = True
                        break
            else:
                is_stale, used_tok = self._judge_with_real_api(item, combined_code)
                llm_tokens += used_tok

            if is_stale:
                flagged.add(item.memory_id)
                hard_dropped.add(item.memory_id)
                item.status = MemoryStatus.OBSOLETE
            else:
                kept.append(item)

        prompt, injected = self.store.render_prompt_context(kept, max_tokens=max_tokens)
        real_ms = (time.perf_counter() - t0) * 1000.0
        total_ms = round(real_ms + simulated_extra_ms, 3)
        return PreparedMemoryContext(
            prompt_context=prompt,
            injected_items=injected,
            flagged_stale_ids=flagged,
            hard_dropped_ids=hard_dropped,
            latency_ms=total_ms,
            injected_tokens=estimate_tokens(prompt),
            llm_calls=llm_calls,
            llm_tokens_used=llm_tokens,
        )


def _get_file_diff(repo: Path, from_sha: str, to_sha: str, file_path: str) -> str:
    import subprocess

    proc = subprocess.run(
        ["git", "diff", "--unified=0", f"{from_sha}..{to_sha}", "--", file_path],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.stdout


def _diff_has_non_comment_code_change(diff_text: str) -> bool:
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@", "diff ", "index ")):
            continue
        if line.startswith(("+", "-")):
            stripped = line[1:].strip()
            if not stripped or stripped.startswith("#"):
                continue
            return True
    return False


class ASTSelfHealingPlugin(BaseMemoryPlugin):
    """Ours: AST 归一化符号锚定 + git diff k-hop（默认 1-hop）零 LLM 过期传播 + 软降级顺手自愈。"""

    def __init__(
        self,
        storage_dir: str | Path,
        *,
        name: str = "Ours: AST-Anchored Self-Healing",
        enable_ast_norm: bool = True,
        enable_1hop: bool = True,
        hop_depth: int | None = None,
        enable_soft_demotion: bool = True,
        ignore_docstring: bool = True,
    ) -> None:
        self.name = name
        self.store = MemoryStore(storage_dir)
        self.enable_ast_norm = enable_ast_norm
        self.hop_depth = hop_depth if hop_depth is not None else (1 if enable_1hop else 0)
        self.enable_1hop = self.hop_depth > 0
        self.enable_soft_demotion = enable_soft_demotion
        self.ignore_docstring = ignore_docstring

    def write_memory(self, repo_path, memory_id, title, content, anchors_spec, tags=None):
        tracker = GitChangeTracker(repo_path, ignore_docstring=self.ignore_docstring)
        sha = tracker.get_head_commit()
        anchors = [
            tracker.create_anchor(fp, sym, max_hops=max(1, self.hop_depth))
            for fp, sym in anchors_spec
        ]
        return self.store.add_memory(
            memory_id=memory_id,
            title=title,
            content=content,
            anchors=anchors,
            commit_sha=sha,
            tags=tags,
        )

    def prepare_context(self, repo_path, query, *, top_k=5, max_tokens=2000):
        # 1. 先从活跃记忆中按相关性检索 Top-k 候选条目（按需懒校验，复杂度从 O(|M|) 降至 O(k)）
        q_tokens = _tokenize(query)
        candidates = self.store.list_active()
        scored = []
        for item in candidates:
            doc_text = f"{item.title} {item.content} {' '.join(item.tags)}"
            sim = _cosine_similarity(q_tokens, _tokenize(doc_text))
            scored.append((sim, item))
        scored.sort(key=lambda x: (-x[0], x[1].memory_id))
        selected = [item for _, item in scored[:top_k]]

        # 2. 仅对召回的 Top-k 候选条目执行零 LLM 锚点校验（git diff + raw_hash + AST/1-hop）并更新状态
        tracker = GitChangeTracker(repo_path, ignore_docstring=self.ignore_docstring)
        report = tracker.check_staleness(
            selected,
            to_commit="HEAD",
            enable_ast_norm=self.enable_ast_norm,
            enable_1hop=self.enable_1hop,
            enable_soft_demotion=self.enable_soft_demotion,
        )
        self.store.save()

        # 3. 按更新后的三态分层渲染 Prompt（VERIFIED 置顶、SUSPECT 降权、OBSOLETE 过滤）
        prompt, injected = self.store.render_prompt_context(selected, max_tokens=max_tokens)
        flagged = report.flagged_memory_ids
        demoted = {
            f.memory_id for f in report.findings if f.new_status == MemoryStatus.SUSPECT
        }
        hard_dropped = {
            f.memory_id for f in report.findings if f.new_status == MemoryStatus.OBSOLETE
        }
        return PreparedMemoryContext(
            prompt_context=prompt,
            injected_items=injected,
            flagged_stale_ids=flagged,
            demoted_ids=demoted,
            hard_dropped_ids=hard_dropped,
            latency_ms=report.elapsed_ms,
            injected_tokens=estimate_tokens(prompt),
            llm_calls=0,
            llm_tokens_used=0,
            report=report,
        )

    def self_heal(
        self,
        repo_path: str | Path,
        memory_id: str,
        *,
        action: str = "refresh",
        updated_content: str | None = None,
        reason: str = "",
    ) -> bool:
        item = self.store.get(memory_id)
        if item is None or item.status == MemoryStatus.OBSOLETE:
            return False
        if action == "obsolete":
            self.store.mark_obsolete(memory_id, reason=reason)
            return True
        self.store.verify_and_refresh(
            memory_id,
            repo_path,
            updated_content=updated_content,
        )
        return True
