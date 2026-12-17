"""一键运行 Mini-Evolve-Py 轻量 5 任务链评测：对比 4 个 Baseline + Ours + 3 项消融。"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))
sys.path.insert(0, str(CODE_ROOT))

from ast_memory.baselines import (
    ASTSelfHealingPlugin,
    BaseMemoryPlugin,
    LLMAdjudicatorPlugin,
    NaiveAppendPlugin,
    NoMemoryPlugin,
    SimpleRAGPlugin,
)
from ast_memory.evaluator import ChainBenchmarkEvaluator, PluginBenchmarkResult
from datasets.mini_chain_builder import build_mini_evolve_repo


def build_plugins(work_root: Path) -> list[BaseMemoryPlugin]:
    stores = work_root / "stores"
    if stores.exists():
        shutil.rmtree(stores)
    return [
        NoMemoryPlugin(),
        NaiveAppendPlugin(stores / "b2_naive"),
        SimpleRAGPlugin(stores / "b3_rag"),
        LLMAdjudicatorPlugin(stores / "b4_llm_mock", mock_mode=True),
        ASTSelfHealingPlugin(
            stores / "ours_full",
            name="Ours: AST-Anchored Self-Healing (Full)",
            enable_ast_norm=True,
            enable_1hop=True,
            enable_soft_demotion=True,
        ),
        ASTSelfHealingPlugin(
            stores / "abl_no_ast_norm",
            name="Ablation: w/o AST-Norm (File Hash)",
            enable_ast_norm=False,
            enable_1hop=True,
            enable_soft_demotion=True,
        ),
        ASTSelfHealingPlugin(
            stores / "abl_no_1hop",
            name="Ablation: w/o 1-Hop Call Graph",
            enable_ast_norm=True,
            enable_1hop=False,
            enable_soft_demotion=True,
        ),
        ASTSelfHealingPlugin(
            stores / "abl_no_soft_demotion",
            name="Ablation: w/o Soft Demotion (Hard Delete)",
            enable_ast_norm=True,
            enable_1hop=True,
            enable_soft_demotion=False,
        ),
    ]


def format_markdown_table(results: list[PluginBenchmarkResult]) -> str:
    headers = [
        "方法 (Method)",
        "Precision",
        "Recall",
        "F1",
        "误杀率 FPR",
        "漏杀率 FNR",
        "盲注过期次数",
        "顺手自愈数",
        "平均延迟 (ms)",
        "额外 LLM 调用",
        "额外 LLM Tokens",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for r in results:
        lines.append(
            f"| {r.plugin_name} | {r.precision:.2f} | {r.recall:.2f} | {r.f1:.2f} | "
            f"{r.false_positive_rate:.2%} | {r.false_negative_rate:.2%} | "
            f"{r.blind_stale_injections} | {r.self_healed_count} | "
            f"{r.avg_latency_ms:.2f} | {r.total_llm_calls} | {r.total_llm_tokens} |"
        )
    return "\n".join(lines)


def main() -> None:
    runtime_dir = CODE_ROOT / ".runtime_mini"
    repo_dir = runtime_dir / "mini_evolve_repo"
    results_dir = CODE_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    repo_path, samples = build_mini_evolve_repo(repo_dir)
    evaluator = ChainBenchmarkEvaluator(repo_path)
    plugins = build_plugins(runtime_dir)

    results: list[PluginBenchmarkResult] = []
    for plugin in plugins:
        res = evaluator.evaluate_plugin(plugin, samples, top_k=10, max_tokens=2000)
        results.append(res)

    md_table = format_markdown_table(results)
    print("\n=== Mini-Evolve-Py (前 5 条链式演化样本) 实测对比结果 ===\n")
    print(md_table)

    json_out = results_dir / "mini_benchmark_report.json"
    json_out.write_text(
        json.dumps(
            {
                "dataset": "Mini-Evolve-Py (5 sequential Git commits)",
                "tasks": [
                    {"task_id": s.task_id, "commit_sha": s.commit_sha, "title": s.title}
                    for s in samples
                ],
                "results": [r.to_dict() for r in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    md_out = results_dir / "mini_benchmark_summary.md"
    md_out.write_text(
        "# Mini-Evolve-Py（前 5 条链式演化样本）实测报告\n\n"
        + md_table
        + "\n\n> 注：`B4: LLM Adjudicator` 在默认离线模式下使用真实源码 Token 估算与 650 ms/call 模拟延迟；设置 `OPENAI_API_KEY` 并将 `mock_mode=False` 即可切换为真实 DeepSeek / OpenAI API 实测。\n",
        encoding="utf-8",
    )
    print(f"\n报告已保存至:\n  - {json_out}\n  - {md_out}")


if __name__ == "__main__":
    main()
