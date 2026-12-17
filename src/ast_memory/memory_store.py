"""文件型持久化记忆存储（JSON + 可读 MEMORY.md）、软降级 Prompt 封装与顺手自愈接口。"""

from __future__ import annotations

import json
from pathlib import Path

from .git_tracker import GitChangeTracker
from .models import ChangeHitType, MemoryItem, MemoryStatus, SymbolAnchor, utc_now_iso


def estimate_tokens(text: str) -> int:
    """轻量 Token 估算（兼顾中英文，用于零依赖离线指标统计）。"""
    if not text:
        return 0
    return max(1, int(len(text) / 3.2))


class MemoryStore:
    """持久化工程记忆库：支持三态生命周期与软降级上下文包装。"""

    def __init__(self, storage_dir: str | Path) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.storage_dir / "memories.json"
        self.markdown_path = self.storage_dir / "MEMORY.md"
        self._items: dict[str, MemoryItem] = {}
        if self.json_path.exists():
            self.load()

    def add_memory(
        self,
        memory_id: str,
        title: str,
        content: str,
        *,
        anchors: list[SymbolAnchor] | None = None,
        commit_sha: str = "",
        tags: list[str] | None = None,
    ) -> MemoryItem:
        item = MemoryItem(
            memory_id=memory_id,
            title=title,
            content=content,
            anchors=list(anchors or []),
            commit_sha=commit_sha,
            status=MemoryStatus.VERIFIED,
            tags=list(tags or []),
        )
        self._items[memory_id] = item
        self.save()
        return item

    def get(self, memory_id: str) -> MemoryItem | None:
        return self._items.get(memory_id)

    def list_all(self) -> list[MemoryItem]:
        return list(self._items.values())

    def list_active(self) -> list[MemoryItem]:
        return [m for m in self._items.values() if m.status != MemoryStatus.OBSOLETE]

    def verify_and_refresh(
        self,
        memory_id: str,
        repo_path: str | Path,
        *,
        updated_content: str | None = None,
        commit_sha: str | None = None,
    ) -> MemoryItem:
        """顺手自愈（Piggyback Self-Healing）：Agent 核验源码后刷新锚点与状态。"""
        item = self._items[memory_id]
        tracker = GitChangeTracker(repo_path)
        head = commit_sha or tracker.get_head_commit()
        refreshed_anchors: list[SymbolAnchor] = []
        for old_anchor in item.anchors:
            try:
                refreshed_anchors.append(
                    tracker.create_anchor(old_anchor.file_path, old_anchor.qualified_name)
                )
            except KeyError:
                # 符号已不存在时保留原记录，或应由调用方 mark_obsolete
                refreshed_anchors.append(old_anchor)
        item.anchors = refreshed_anchors
        if updated_content is not None:
            item.content = updated_content
        item.commit_sha = head
        item.status = MemoryStatus.VERIFIED
        item.hit_type = ChangeHitType.NONE
        item.stale_reason = ""
        item.updated_at = utc_now_iso()
        self.save()
        return item

    def mark_obsolete(self, memory_id: str, reason: str = "") -> MemoryItem:
        """将确认失效的记忆归档为 OBSOLETE，后续不再注入。"""
        item = self._items[memory_id]
        item.status = MemoryStatus.OBSOLETE
        item.stale_reason = reason or item.stale_reason or "已由 Agent 确认失效"
        item.updated_at = utc_now_iso()
        self.save()
        return item

    def render_prompt_context(
        self,
        items: list[MemoryItem] | None = None,
        *,
        max_tokens: int = 2000,
    ) -> tuple[str, list[MemoryItem]]:
        """按三态语义生成软降级 Prompt 注入文本，并严格控制 Token 预算。"""
        candidates = items if items is not None else self.list_active()
        # VERIFIED 优先于 SUSPECT，OBSOLETE 绝不注入
        ordered = sorted(
            [m for m in candidates if m.status != MemoryStatus.OBSOLETE],
            key=lambda m: (0 if m.status == MemoryStatus.VERIFIED else 1, m.memory_id),
        )
        blocks: list[str] = []
        injected: list[MemoryItem] = []
        used_tokens = 0

        for item in ordered:
            anchor_desc = ", ".join(a.symbol_key for a in item.anchors) or "无代码锚点"
            if item.status == MemoryStatus.VERIFIED:
                block = (
                    f"- [已验证项目规范 | VERIFIED] ({item.memory_id}) {item.title}: "
                    f"{item.content} [锚点: {anchor_desc}]"
                )
            else:
                block = (
                    f"- [历史参考 - 待核实 | SUSPECT] ({item.memory_id}) {item.title}: "
                    f"早期版本中曾记录“{item.content}”，但关联代码或 1-hop 依赖已发生变更"
                    f"（{item.stale_reason}）。请在阅读最新源码确认后再决定是否沿用，"
                    f"并在核实后调用自愈接口刷新记忆状态。[锚点: {anchor_desc}]"
                )
            blk_tokens = estimate_tokens(block)
            if used_tokens + blk_tokens > max_tokens:
                break
            blocks.append(block)
            injected.append(item)
            used_tokens += blk_tokens

        if not blocks:
            return "", []
        header = "## 项目长期记忆（AST-Anchored Self-Healing Memory）\n"
        return header + "\n".join(blocks), injected

    def save(self) -> None:
        payload = {
            "schema_version": "1.0",
            "memories": [m.to_dict() for m in self._items.values()],
        }
        self.json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._render_markdown()

    def load(self) -> None:
        raw = json.loads(self.json_path.read_text(encoding="utf-8"))
        self._items = {
            m["memory_id"]: MemoryItem.from_dict(m) for m in raw.get("memories", [])
        }

    def _render_markdown(self) -> None:
        lines = ["# Project Long-Term Memory (Auto-Synced)\n"]
        for item in self._items.values():
            anchors_str = ", ".join(f"`{a.symbol_key}` (`{a.ast_hash[:8]}`)" for a in item.anchors)
            lines.append(f"## [{item.status.value}] {item.memory_id} - {item.title}")
            lines.append(f"- **Commit**: `{item.commit_sha}`")
            lines.append(f"- **Anchors**: {anchors_str or 'None'}")
            lines.append(f"- **Content**: {item.content}")
            if item.stale_reason:
                lines.append(f"- **Stale Reason**: {item.stale_reason}")
            lines.append("")
        self.markdown_path.write_text("\n".join(lines), encoding="utf-8")
