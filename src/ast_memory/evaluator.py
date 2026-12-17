"""链式代码库演化评测器：统计过期检测 Precision/Recall、误杀/漏杀率、盲注风险与维护开销。"""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .baselines import BaseMemoryPlugin
from .models import MemoryStatus


@dataclass
class ChainTaskSample:
    """链式代码演化评测中的单个任务节点。"""

    task_id: str
    commit_sha: str
    title: str
    query: str
    ground_truth_stale_ids: set[str] = field(default_factory=set)
    ground_truth_valid_ids: set[str] = field(default_factory=set)
    write_memories: list[dict[str, Any]] = field(default_factory=list)
    self_heal_actions: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PluginBenchmarkResult:
    """单个记忆插件在整条链上的汇总指标。"""

    plugin_name: str
    tasks_evaluated: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    false_negative_rate: float
    blind_stale_injections: int
    soft_demoted_count: int
    self_healed_count: int
    avg_latency_ms: float
    total_llm_calls: int
    total_llm_tokens: int
    total_injected_tokens: int
    step_logs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChainBenchmarkEvaluator:
    """在真实 Git 仓库历史提交上按时间顺序回放任务链并评估各插件。"""

    def __init__(self, repo_path: str | Path) -> None:
        self.repo_path = Path(repo_path).resolve()

    def _checkout(self, commit_sha: str) -> None:
        subprocess.run(
            ["git", "checkout", "--quiet", "--force", commit_sha],
            cwd=str(self.repo_path),
            check=True,
            capture_output=True,
            text=True,
        )

    def evaluate_plugin(
        self,
        plugin: BaseMemoryPlugin,
        samples: list[ChainTaskSample],
        *,
        top_k: int = 10,
        max_tokens: int = 2000,
    ) -> PluginBenchmarkResult:
        tp = fp = fn = tn = 0
        blind_stale_injections = 0
        soft_demoted_count = 0
        self_healed_count = 0
        latencies: list[float] = []
        total_llm_calls = 0
        total_llm_tokens = 0
        total_injected_tokens = 0
        step_logs: list[dict[str, Any]] = []

        for sample in samples:
            self._checkout(sample.commit_sha)

            # 1. 新任务开始前准备记忆上下文（触发过期检测）
            prep = plugin.prepare_context(
                self.repo_path,
                sample.query,
                top_k=top_k,
                max_tokens=max_tokens,
            )
            latencies.append(prep.latency_ms)
            total_llm_calls += prep.llm_calls
            total_llm_tokens += prep.llm_tokens_used
            total_injected_tokens += prep.injected_tokens
            soft_demoted_count += len(prep.demoted_ids)

            # 2. 对比真值（仅对带有真值标注的演进检查步统计混淆矩阵）
            flagged = prep.flagged_stale_ids
            gt_stale = sample.ground_truth_stale_ids
            gt_valid = sample.ground_truth_valid_ids

            step_tp = len(flagged & gt_stale)
            step_fp = len(flagged & gt_valid)
            step_fn = len(gt_stale - flagged)
            step_tn = len(gt_valid - flagged)
            tp += step_tp
            fp += step_fp
            fn += step_fn
            tn += step_tn

            # 统计“盲目把过期记忆当 VERIFIED 注入 Prompt”的危险次数
            step_blind = sum(
                1
                for item in prep.injected_items
                if item.memory_id in gt_stale and item.status == MemoryStatus.VERIFIED
            )
            blind_stale_injections += step_blind

            # 3. 模拟 Agent 在读取最新代码后执行顺手自愈
            step_healed = 0
            for heal in sample.self_heal_actions:
                mid = heal["memory_id"]
                if mid in prep.demoted_ids:
                    ok = plugin.self_heal(
                        self.repo_path,
                        mid,
                        action=heal.get("action", "refresh"),
                        updated_content=heal.get("updated_content"),
                        reason=heal.get("reason", ""),
                    )
                    if ok:
                        step_healed += 1
                        self_healed_count += 1

            # 4. 任务完成后写入新发现的项目记忆
            for wm in sample.write_memories:
                plugin.write_memory(
                    self.repo_path,
                    memory_id=wm["memory_id"],
                    title=wm["title"],
                    content=wm["content"],
                    anchors_spec=wm.get("anchors", []),
                    tags=wm.get("tags", []),
                )

            step_logs.append(
                {
                    "task_id": sample.task_id,
                    "commit_sha": sample.commit_sha,
                    "title": sample.title,
                    "flagged_ids": sorted(flagged),
                    "demoted_ids": sorted(prep.demoted_ids),
                    "hard_dropped_ids": sorted(prep.hard_dropped_ids),
                    "tp": step_tp,
                    "fp": step_fp,
                    "fn": step_fn,
                    "tn": step_tn,
                    "blind_stale_injections": step_blind,
                    "self_healed": step_healed,
                    "latency_ms": prep.latency_ms,
                    "llm_calls": prep.llm_calls,
                    "llm_tokens": prep.llm_tokens_used,
                    "injected_tokens": prep.injected_tokens,
                }
            )

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

        return PluginBenchmarkResult(
            plugin_name=plugin.name,
            tasks_evaluated=len(samples),
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            false_positive_rate=round(fpr, 4),
            false_negative_rate=round(fnr, 4),
            blind_stale_injections=blind_stale_injections,
            soft_demoted_count=soft_demoted_count,
            self_healed_count=self_healed_count,
            avg_latency_ms=round(avg_latency, 3),
            total_llm_calls=total_llm_calls,
            total_llm_tokens=total_llm_tokens,
            total_injected_tokens=total_injected_tokens,
            step_logs=step_logs,
        )
