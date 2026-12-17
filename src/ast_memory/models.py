"""核心数据结构定义：符号锚点、三态记忆条目与过期检测报告。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    """返回 ISO-8601 格式的 UTC 时间戳。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStatus(str, Enum):
    """记忆条目三态生命周期。"""

    VERIFIED = "VERIFIED"   # 已验证有效，正常注入上下文
    SUSPECT = "SUSPECT"     # 检测到关联代码变更，软降级为待核实参考
    OBSOLETE = "OBSOLETE"   # 已确认过时/失效，不再注入


class ChangeHitType(str, Enum):
    """静态过期检测命中类型。"""

    NONE = "NONE"
    DIRECT_HIT = "DIRECT_HIT"
    INDIRECT_1HOP_HIT = "INDIRECT_1HOP_HIT"
    SYMBOL_DELETED = "SYMBOL_DELETED"
    FILE_DELETED = "FILE_DELETED"
    LLM_FLAGGED = "LLM_FLAGGED"


@dataclass
class SymbolInfo:
    """Tree-sitter 解析得到的单个 Python 代码符号信息。"""

    file_path: str
    qualified_name: str
    symbol_type: str  # "function" | "method" | "class"
    start_line: int
    end_line: int
    ast_hash: str
    raw_hash: str
    calls: list[str] = field(default_factory=list)

    @property
    def symbol_key(self) -> str:
        """全局唯一符号键：<posix_path>::<qualified_name>。"""
        return f"{self.file_path}::{self.qualified_name}"


@dataclass
class SymbolAnchor:
    """记忆条目的细粒度 AST 符号锚点。"""

    file_path: str
    qualified_name: str
    ast_hash: str
    raw_hash: str = ""
    start_line: int = 0
    end_line: int = 0
    direct_callees: list[str] = field(default_factory=list)
    callee_hashes: dict[str, str] = field(default_factory=dict)
    callee_raw_hashes: dict[str, str] = field(default_factory=dict)

    @property
    def symbol_key(self) -> str:
        return f"{self.file_path}::{self.qualified_name}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SymbolAnchor:
        return cls(
            file_path=data["file_path"],
            qualified_name=data["qualified_name"],
            ast_hash=data["ast_hash"],
            raw_hash=data.get("raw_hash", ""),
            start_line=int(data.get("start_line", 0)),
            end_line=int(data.get("end_line", 0)),
            direct_callees=list(data.get("direct_callees", [])),
            callee_hashes=dict(data.get("callee_hashes", {})),
            callee_raw_hashes=dict(data.get("callee_raw_hashes", {})),
        )


@dataclass
class MemoryItem:
    """持久化工程记忆条目。"""

    memory_id: str
    title: str
    content: str
    anchors: list[SymbolAnchor] = field(default_factory=list)
    commit_sha: str = ""
    status: MemoryStatus = MemoryStatus.VERIFIED
    stale_reason: str = ""
    hit_type: ChangeHitType = ChangeHitType.NONE
    tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "title": self.title,
            "content": self.content,
            "anchors": [anchor.to_dict() for anchor in self.anchors],
            "commit_sha": self.commit_sha,
            "status": self.status.value,
            "stale_reason": self.stale_reason,
            "hit_type": self.hit_type.value,
            "tags": list(self.tags),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryItem:
        return cls(
            memory_id=data["memory_id"],
            title=data["title"],
            content=data["content"],
            anchors=[SymbolAnchor.from_dict(a) for a in data.get("anchors", [])],
            commit_sha=data.get("commit_sha", ""),
            status=MemoryStatus(data.get("status", MemoryStatus.VERIFIED.value)),
            stale_reason=data.get("stale_reason", ""),
            hit_type=ChangeHitType(data.get("hit_type", ChangeHitType.NONE.value)),
            tags=list(data.get("tags", [])),
            created_at=data.get("created_at", utc_now_iso()),
            updated_at=data.get("updated_at", utc_now_iso()),
        )


@dataclass
class StalenessFinding:
    """单条记忆的过期检测结果。"""

    memory_id: str
    previous_status: MemoryStatus
    new_status: MemoryStatus
    hit_type: ChangeHitType
    affected_symbols: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class StalenessReport:
    """一次仓库演化后的记忆过期检测报告。"""

    from_commit: str
    to_commit: str
    elapsed_ms: float
    changed_files: list[str] = field(default_factory=list)
    findings: list[StalenessFinding] = field(default_factory=list)
    direct_hits: int = 0
    indirect_hits: int = 0
    unchanged_count: int = 0
    llm_calls: int = 0
    llm_tokens_used: int = 0

    @property
    def flagged_memory_ids(self) -> set[str]:
        """本轮被判定为过期（SUSPECT 或 OBSOLETE）的记忆 ID 集合。"""
        return {
            f.memory_id
            for f in self.findings
            if f.new_status in (MemoryStatus.SUSPECT, MemoryStatus.OBSOLETE)
        }
