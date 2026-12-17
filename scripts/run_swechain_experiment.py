"""SWE-Chain 真实开源仓库 + Docker 沙箱 + 真实 LLM 端到端主实验脚本。

默认使用官方 SWE-Chain (`arXiv:2605.14415`) 最轻量、100% 离线可测的纯 Python 升级链 `pyjwt`：
1. 从 PyPI 下载精确历史版本 sdist（含完整官方 `tests/`），构建真实本地 Git 版本提交史；
2. 基于官方 `pyjwt-2.Dockerfile` 构建轻量隔离测试镜像 `swechain-pyjwt-test:latest`（仅 ~220 MB）；
3. 支持 `--setup-only` 先做零 API 费用的 Docker + 官方测试套件校验（验证旧版通过旧测、旧版跑新版隐藏测试失败、新版通过新版测试）；
4. 支持 `--plugins b1,b2,b2_plus,b4,ours` 在连续多版本链上对比全部方法的真实 Docker `pytest` 通过率、回归数、交互轮次、Token/美元成本、过期校验延迟与顺手自愈数。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))
sys.path.insert(0, str(CODE_ROOT))

from ast_memory.agent_harness import (
    AGENT_TOOLS_SCHEMA,
    CodingAgentHarness,
    extract_modified_symbols_from_patch,
    git_reset_checkout,
    git_run,
    load_dotenv_if_present,
)
from ast_memory.baselines import (
    ASTSelfHealingPlugin,
    BaseMemoryPlugin,
    LLMAdjudicatorPlugin,
    NaiveAppendPlugin,
    NoMemoryPlugin,
    OneSentenceFixPlugin,
    SimpleRAGPlugin,
)
from ast_memory.docker_runner import DockerSandboxRunner


def _safe_rmtree(path: Path) -> None:
    if not path.exists():
        return

    def _onexc(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=_onexc)


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "ast-memory-scholar/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ast-memory-scholar/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def download_pyjwt_sdists(versions: list[str]) -> dict[str, Path]:
    """从 PyPI 下载指定版本的 PyJWT sdist（.tar.gz，包含完整官方 tests/ 套件）。"""
    meta = _fetch_json("https://pypi.org/pypi/PyJWT/json")
    releases = meta.get("releases", {})
    cache_dir = CODE_ROOT / ".repos" / "pypi_sdist" / "pyjwt"
    out: dict[str, Path] = {}
    for ver in versions:
        chosen = None
        for rf in releases.get(ver, []):
            if rf.get("packagetype") == "sdist":
                chosen = rf
                break
        if chosen is None:
            raise RuntimeError(f"PyPI 上未找到 PyJWT=={ver} 的 sdist 源码包")
        out[ver] = _download(chosen["url"], cache_dir / chosen["filename"])
    return out


def extract_sdist_to_dir(tar_path: Path, dest_dir: Path) -> None:
    """将 .tar.gz 解压并去掉顶层包目录（如 PyJWT-2.0.0/），直接平铺到 dest_dir。"""
    # 清空除 .git 外的旧文件
    for item in list(dest_dir.iterdir()):
        if item.name == ".git":
            continue
        if item.is_dir():
            _safe_rmtree(item)
        else:
            item.unlink()

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = member.name.replace("\\", "/").split("/")
            if len(parts) <= 1:
                continue
            rel = Path(*parts[1:])
            target = dest_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            fobj = tf.extractfile(member)
            if fobj is not None:
                target.write_bytes(fobj.read())


def build_pyjwt_git_repo(versions: list[str], repo_dir: Path) -> dict[str, str]:
    """将 PyJWT 连续真实版本构建成带 tag 的真实本地 Git 仓库，返回 version -> commit_sha。"""
    sdists = download_pyjwt_sdists(versions)
    _safe_rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)

    git_run(repo_dir, ["init"])
    git_run(repo_dir, ["config", "user.email", "scholar@example.com"])
    git_run(repo_dir, ["config", "user.name", "SWE-Chain Local"])

    ver_to_sha: dict[str, str] = {}
    for ver in versions:
        extract_sdist_to_dir(sdists[ver], repo_dir)
        git_run(repo_dir, ["add", "-A"])
        git_run(repo_dir, ["commit", "-m", f"release: PyJWT {ver}"])
        sha = git_run(repo_dir, ["rev-parse", "--short", "HEAD"]).stdout.strip()
        git_run(repo_dir, ["tag", f"v{ver}"])
        ver_to_sha[ver] = sha
    return ver_to_sha


def ensure_pyjwt_docker_image(runner: DockerSandboxRunner, tag: str = "swechain-pyjwt-test:latest") -> str:
    """基于官方 pyjwt-2.Dockerfile 构建极轻量隔离测试镜像（~220MB）。"""
    if runner.image_exists(tag):
        return tag
    print(f"[Docker] 正在构建轻量测试镜像 {tag}（基于 python:3.9-slim + pytest + cryptography）...")
    ctx = CODE_ROOT / ".runtime_swechain" / "docker_ctx"
    ctx.mkdir(parents=True, exist_ok=True)
    df = ctx / "Dockerfile"
    df.write_text(
        "FROM python:3.9-slim\n"
        "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1\n"
        'RUN pip install --no-cache-dir "pytest>=8,<9" cryptography\n'
        "WORKDIR /workspace\n",
        encoding="utf-8",
    )
    subprocess.run(["docker", "build", "-t", tag, "-f", str(df), str(ctx)], check=True)
    return tag


def copy_tests_from_tag(repo_dir: Path, target_tag: str) -> None:
    """把目标版本的官方隐藏测试目录 `tests/` 检出覆盖到当前工作区（保留 Agent 修改的源码 `jwt/`）。"""
    git_run(repo_dir, ["checkout", target_tag, "--", "tests"])


def load_spec_and_diff(version: str) -> tuple[str, str]:
    meta_root = CODE_ROOT / "datasets" / "raw" / "swe_chain" / "metadata" / "pyjwt_2.0.0_to_2.12.1" / version
    spec_files = list((meta_root / "synthetic").glob("*_specs.md"))
    diff_files = list((meta_root / "differences").glob("code_diff*_py.diff"))
    spec_text = spec_files[0].read_text(encoding="utf-8", errors="replace") if spec_files else f"Upgrade PyJWT to {version}"
    code_diff = diff_files[0].read_text(encoding="utf-8", errors="replace") if diff_files else ""
    return spec_text, code_diff


def make_plugin(plugin_key: str, store_dir: Path, api_base: str, api_key: str, model: str) -> BaseMemoryPlugin:
    if plugin_key == "b1":
        return NoMemoryPlugin()
    if plugin_key == "b2":
        return NaiveAppendPlugin(store_dir)
    if plugin_key == "b2_plus":
        return OneSentenceFixPlugin(store_dir)
    if plugin_key == "b3":
        return SimpleRAGPlugin(store_dir)
    if plugin_key == "b4":
        return LLMAdjudicatorPlugin(
            store_dir,
            mock_mode=False,
            api_base=api_base,
            api_key=api_key,
            model=model,
        )
    if plugin_key == "ours":
        return ASTSelfHealingPlugin(store_dir, name="Ours: AST-Anchored Self-Healing (Full)", hop_depth=1)
    if plugin_key == "abl_no_ast":
        return ASTSelfHealingPlugin(store_dir, name="Ablation: w/o AST-Norm", enable_ast_norm=False)
    if plugin_key == "abl_no_1hop":
        return ASTSelfHealingPlugin(store_dir, name="Ablation: w/o 1-Hop", hop_depth=0)
    if plugin_key == "abl_no_soft":
        return ASTSelfHealingPlugin(store_dir, name="Ablation: w/o Soft Demotion", enable_soft_demotion=False)
    raise ValueError(f"未知插件: {plugin_key}")


def verify_setup_in_docker(repo_dir: Path, versions: list[str], runner: DockerSandboxRunner, image: str) -> None:
    """零 API 费用验证：检查每个版本在 Docker 中跑官方 pytest 的基准通过数与跨版本 FAIL->PASS 信号。"""
    print("\n=== Docker 官方测试套件冒烟校验（PyJWT SWE-Chain）===")
    for idx in range(len(versions) - 1):
        v_old, v_new = versions[idx], versions[idx + 1]
        git_reset_checkout(repo_dir, f"v{v_old}")
        res_old = runner.run_pytest(repo_dir, ["tests"], image=image, extra_args="-q --tb=no")

        # 把 v_new 的隐藏测试覆盖到 v_old 源码上 -> 应观察到失败（真实 FAIL_TO_PASS 任务信号！）
        copy_tests_from_tag(repo_dir, f"v{v_new}")
        res_cross = runner.run_pytest(repo_dir, ["tests"], image=image, extra_args="-q --tb=no")

        # 切到 v_new 完整官方源码 -> 应全部通过（Gold Patch 验证）
        git_reset_checkout(repo_dir, f"v{v_new}")
        res_gold = runner.run_pytest(repo_dir, ["tests"], image=image, extra_args="-q --tb=no")

        spec_text, code_diff = load_spec_and_diff(v_new)
        print(
            f"  [{v_old} -> {v_new}] "
            f"旧版自测: {res_old.passed_count} pass / {res_old.failed_count} fail | "
            f"旧码跑新测(待修): {res_cross.passed_count} pass / {res_cross.failed_count} fail | "
            f"新版官方(Gold): {res_gold.passed_count} pass / {res_gold.failed_count} fail ({res_gold.elapsed_ms:.0f} ms) | "
            f"spec={len(spec_text)} chars, diff={len(code_diff)} chars"
        )


def measure_gold_test_counts(
    repo_dir: Path,
    versions: list[str],
    runner: DockerSandboxRunner,
    image: str,
) -> dict[str, int]:
    """预先在 Docker 中测出每个目标版本官方 Gold 测试套件的总用例数，避免 ImportError 导致分母失真。"""
    counts: dict[str, int] = {}
    for ver in versions[1:]:
        git_reset_checkout(repo_dir, f"v{ver}")
        res = runner.run_pytest(repo_dir, ["tests"], image=image, extra_args="-q --tb=no")
        counts[ver] = max(1, res.passed_count)
    return counts


def run_plugin_chain(
    plugin_key: str,
    versions: list[str],
    repo_dir: Path,
    runner: DockerSandboxRunner,
    image: str,
    model: str,
    max_turns: int,
    gold_counts: dict[str, int],
) -> dict:
    """在连续真实 PyJWT 版本升级链上运行单个插件并记录全部论文硬指标。"""
    runtime_store = CODE_ROOT / ".runtime_swechain" / f"store_{plugin_key}"
    _safe_rmtree(runtime_store)

    harness = CodingAgentHarness(repo_dir, runner, docker_image=image, model=model)
    if not harness.api_key:
        raise RuntimeError("未检测到 OPENAI_API_KEY，请检查 .env 配置。")

    plugin = make_plugin(plugin_key, runtime_store, harness.api_base, harness.api_key, model)

    # 先在初始版本 v0 播种 2 条代表性跨模块初始项目记忆（模拟“已有历史会话沉淀的 PyJWT 仓库记忆”，
    # 确保第 1 步及后续演进中所有方法均面对真实的过期与复用场景）
    v0 = versions[0]
    git_reset_checkout(repo_dir, f"v{v0}")
    initial_seeds = [
        (
            "mem_jwk_init",
            "PyJWK 算法加载与 from_jwk 约束",
            "PyJWK.__init__() 依赖各算法类的 from_jwk() 解析 JSON 字符串，调用前要求输入必须是标准 JSON 字符串且包含显式 alg 字段。",
            [("jwt/api_jwk.py", "PyJWK.__init__")],
            ["jwk", "from_jwk", "algorithms", "PyJWK"],
        ),
        (
            "mem_jws_verify",
            "PyJWS 签名验证与 EC 密钥约束",
            "PyJWS._verify_signature() 调用算法 verify() 时，EC 算法仅接受公钥对象，传入私钥会导致验证异常；禁用 verify_signature 时会跳过所有 claim 校验。",
            [("jwt/api_jws.py", "PyJWS._verify_signature")],
            ["jws", "verify", "ECAlgorithm", "signature", "decode"],
        ),
    ]
    for mid, title, content, anchors, tags in initial_seeds:
        try:
            plugin.write_memory(repo_dir, mid, title, content, anchors, tags=tags)
        except KeyError:
            pass

    step_records = []
    for idx in range(len(versions) - 1):
        v_old, v_new = versions[idx], versions[idx + 1]
        spec_text, gold_diff = load_spec_and_diff(v_new)
        git_reset_checkout(repo_dir, f"v{v_old}")

        # 1. 新版本任务开始前：触发记忆过期检测与上下文注入
        prep = plugin.prepare_context(repo_dir, spec_text, top_k=6, max_tokens=1800)

        # 2. 运行真实 Coding Agent 多轮求解（带 Docker pytest 工具 + 顺手自愈工具）
        sys_prompt = (
            "You are an expert Python software engineer upgrading the `PyJWT` library inside a Docker test sandbox. "
            "Use tools (`list_files`, `search_code`, `read_file`, `edit_file`, `write_file`, `run_tests`, "
            "`refresh_memory`, `mark_memory_obsolete`, `finish`) efficiently to satisfy the upgrade specification. "
            "Do NOT edit files inside `tests/`; only edit source files under `jwt/`. "
            "If any memory item is marked [SUSPECT], inspect the latest source code first and call "
            "`refresh_memory` or `mark_memory_obsolete` once verified.\n\n"
            + (prep.prompt_context or "")
        )
        user_prompt = (
            f"Upgrade PyJWT from `{v_old}` to `{v_new}` according to the following official specification:\n\n"
            f"{spec_text[:6000]}\n\n"
            "You may run existing tests via `run_tests` with targets like `[\"tests/test_algorithms.py\"]` "
            "to ensure no regressions. Call `finish` when all required changes in `jwt/` are complete."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        turns = prompt_tok = comp_tok = cached_tok = 0
        healed = [0]
        learned_rule = ""

        print(f"  [{plugin.name}] 正在求解 {v_old} -> {v_new} (flagged={sorted(prep.flagged_stale_ids)}, mem_ms={prep.latency_ms}) ...")
        for _ in range(max_turns):
            turns += 1
            resp = harness._call_chat_api(messages)
            usage = resp.get("usage", {})
            prompt_tok += int(usage.get("prompt_tokens", 0))
            comp_tok += int(usage.get("completion_tokens", 0))
            cached_tok += int(
                usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
                or usage.get("prompt_cache_hit_tokens", 0)
            )
            msg = resp["choices"][0]["message"]
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break
            finished = False
            for tc in tool_calls:
                fn = tc["function"]["name"]
                try:
                    fargs = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    fargs = {}
                if fn == "finish":
                    learned_rule = fargs.get("learned_rule") or fargs.get("summary", "")
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "Finished."})
                    finished = True
                    break
                out = harness._exec_tool(fn, fargs, plugin, healed)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out[:3500]})
            if finished:
                break

        # 3. Docker 隐藏测试验收：
        #    (a) 先跑 v_old 的旧测试套件 -> 衡量回归破坏（Regression）
        res_reg = runner.run_pytest(repo_dir, ["tests"], image=image, extra_args="-q --tb=no")
        #    (b) 再覆盖 v_new 的官方隐藏测试套件 -> 衡量目标版本升级通过率
        copy_tests_from_tag(repo_dir, f"v{v_new}")
        res_target = runner.run_pytest(repo_dir, ["tests"], image=image, extra_args="-q --tb=no")

        gold_total = gold_counts.get(v_new, max(1, res_target.passed_count + res_target.failed_count))
        target_pass_rate = round(min(100.0, res_target.passed_count / gold_total * 100.0), 2)
        cost_usd = round(
            (prompt_tok / 1_000_000) * harness.input_cost_per_1m
            + (comp_tok / 1_000_000) * harness.output_cost_per_1m,
            5,
        )

        # 4. 推进到官方 v_new 并自动沉淀带 AST 锚定的新经验记忆供下一步演化检验
        git_reset_checkout(repo_dir, f"v{v_new}")
        anchors_new = extract_modified_symbols_from_patch(repo_dir, gold_diff)
        if anchors_new:
            plugin.write_memory(
                repo_dir,
                memory_id=f"mem_pyjwt_{v_new}",
                title=f"PyJWT {v_new} 升级规范与变更",
                content=(learned_rule or spec_text.splitlines()[0])[:280],
                anchors_spec=anchors_new[:3],
                tags=["pyjwt", v_new],
            )

        rec = {
            "transition": f"{v_old} -> {v_new}",
            "full_resolved": res_target.passed,
            "target_passed": res_target.passed_count,
            "target_gold_total": gold_total,
            "target_failed": res_target.failed_count,
            "target_pass_rate_pct": target_pass_rate,
            "regression_failed": res_reg.failed_count,
            "turns": turns,
            "agent_tokens": prompt_tok + comp_tok,
            "cached_tokens": cached_tok,
            "cost_usd": cost_usd,
            "mem_latency_ms": prep.latency_ms,
            "aux_llm_calls": prep.llm_calls,
            "aux_llm_tokens": prep.llm_tokens_used,
            "flagged_stale_ids": sorted(prep.flagged_stale_ids),
            "demoted_ids": sorted(prep.demoted_ids),
            "self_healed": healed[0],
        }
        step_records.append(rec)
        print(
            f"    => target_pass={rec['target_passed']}/{gold_total} ({target_pass_rate}%), "
            f"full_resolved={rec['full_resolved']}, reg_fail={rec['regression_failed']}, "
            f"turns={turns}, cost=${cost_usd:.4f}, aux_llm={rec['aux_llm_calls']}/{rec['aux_llm_tokens']}tok, "
            f"self_healed={rec['self_healed']}",
            flush=True,
        )

    n = len(step_records)
    return {
        "method": plugin.name,
        "plugin_key": plugin_key,
        "steps": n,
        "full_resolved_count": sum(1 for r in step_records if r["full_resolved"]),
        "avg_target_pass_rate_pct": round(sum(r["target_pass_rate_pct"] for r in step_records) / max(1, n), 2),
        "total_regression_failures": sum(r["regression_failed"] for r in step_records),
        "avg_turns": round(sum(r["turns"] for r in step_records) / max(1, n), 2),
        "total_agent_tokens": sum(r["agent_tokens"] for r in step_records),
        "total_cost_usd": round(sum(r["cost_usd"] for r in step_records), 5),
        "avg_mem_latency_ms": round(sum(r["mem_latency_ms"] for r in step_records) / max(1, n), 2),
        "total_aux_llm_calls": sum(r["aux_llm_calls"] for r in step_records),
        "total_aux_llm_tokens": sum(r["aux_llm_tokens"] for r in step_records),
        "total_self_healed": sum(r["self_healed"] for r in step_records),
        "details": step_records,
    }


def main() -> None:
    load_dotenv_if_present(CODE_ROOT / ".env")
    default_model = os.getenv("OPENAI_MODEL", "deepseek-chat")

    parser = argparse.ArgumentParser(description="SWE-Chain PyJWT 真实 Docker 端到端主实验")
    parser.add_argument("--setup-only", action="store_true", help="仅准备 Git 仓库、构建 Docker 镜像并校验官方单测")
    parser.add_argument(
        "--versions",
        default="2.0.0,2.0.1,2.1.0,2.2.0",
        help="连续升级版本序列（逗号分隔），默认前 3 次跃迁 2.0.0->2.0.1->2.1.0->2.2.0",
    )
    parser.add_argument(
        "--plugins",
        default="b1,b2,b2_plus,b4,ours",
        help="要对比的方法列表（逗号分隔）：b1,b2,b2_plus,b3,b4,ours,abl_no_ast,abl_no_1hop,abl_no_soft",
    )
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--max-turns", type=int, default=14)
    args = parser.parse_args()

    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    runner = DockerSandboxRunner()
    ok, info = runner.check_engine()
    if not ok:
        raise SystemExit(f"Docker 引擎未就绪，请先确认 Docker Desktop 运行正常：{info}")
    print(f"[Docker OK] {info}")

    image = ensure_pyjwt_docker_image(runner)
    repo_dir = CODE_ROOT / ".runtime_swechain" / "pyjwt_repo"
    print(f"[Git] 正在基于 PyPI 官方源码包构建 PyJWT 真实版本仓库 ({' -> '.join(versions)}) ...")
    ver_shas = build_pyjwt_git_repo(versions, repo_dir)
    print("  版本提交映射:", ver_shas)

    if args.setup_only:
        verify_setup_in_docker(repo_dir, versions, runner, image)
        return

    gold_counts = measure_gold_test_counts(repo_dir, versions, runner, image)
    print("  各版本官方 Gold 测试总数:", gold_counts, flush=True)

    out_dir = CODE_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "swechain_pyjwt_docker_results.json"
    out_md = out_dir / "swechain_pyjwt_docker_summary.md"

    plugin_keys = [k.strip() for k in args.plugins.split(",") if k.strip()]
    summaries = []
    for key in plugin_keys:
        print(f"\n================ 运行插件: {key} ================", flush=True)
        summary = run_plugin_chain(
            key, versions, repo_dir, runner, image, args.model, args.max_turns, gold_counts
        )
        summaries.append(summary)
        # 每跑完一个插件立即增量落盘，防止中途意外丢数据
        out_json.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# SWE-Chain `pyjwt` 真实 Docker 端到端主实验报告（`{' → '.join(versions)}`，model=`{args.model}`）\n",
        "| 方法 (Method) | 完全通过版本数 | 平均测试通过率 | 回归失败总数 | 平均轮次 | Agent 总 Tokens | 总费用 ($) | 记忆检测延迟 (ms) | 额外 LLM 裁判 (次/Tok) | 顺手自愈数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for s in summaries:
        md_lines.append(
            f"| {s['method']} | {s['full_resolved_count']}/{s['steps']} | "
            f"**{s['avg_target_pass_rate_pct']:.2f}%** | {s['total_regression_failures']} | "
            f"{s['avg_turns']:.1f} | {s['total_agent_tokens']:,} | ${s['total_cost_usd']:.4f} | "
            f"{s['avg_mem_latency_ms']:.2f} | {s['total_aux_llm_calls']} / {s['total_aux_llm_tokens']:,} | "
            f"{s['total_self_healed']} |"
        )

    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))
    print(f"\n结果已保存至:\n  - {out_md}\n  - {out_json}")


if __name__ == "__main__":
    main()
