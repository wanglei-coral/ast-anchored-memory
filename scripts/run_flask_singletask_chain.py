"""SWE-Chain `Flask` 单 PR 任务链 Docker 端到端主实验脚本（第二个独立领域仓库：Web 框架）。

覆盖官方 SWE-Chain `flask` (`2.0.0 -> 2.0.1 -> 2.0.2 -> 2.0.3 -> 2.1.0`) 跨 4 个真实版本的 5 个单 PR 任务，
在隔离 Docker 容器（`swechain-flask-test:latest`）中以官方隐藏 `pytest` 用例验收，
对比 `B1`、`B2`、`B2+ (2610.30571)`、`B4 (真实 LLM 裁判)`、`Ours` 及 3 项消融变体。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))
sys.path.insert(0, str(CODE_ROOT))

from ast_memory.agent_harness import (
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


def download_flask_sdists(versions: list[str]) -> dict[str, Path]:
    meta = _fetch_json("https://pypi.org/pypi/Flask/json")
    releases = meta.get("releases", {})
    cache_dir = CODE_ROOT / ".repos" / "pypi_sdist" / "flask"
    out: dict[str, Path] = {}
    for ver in versions:
        chosen = None
        for rf in releases.get(ver, []):
            if rf.get("packagetype") == "sdist":
                chosen = rf
                break
        if chosen is None:
            raise RuntimeError(f"PyPI 未找到 Flask=={ver} 的 sdist")
        out[ver] = _download(chosen["url"], cache_dir / chosen["filename"])
    return out


def extract_sdist_to_dir(tar_path: Path, dest_dir: Path) -> None:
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


def build_flask_git_repo(versions: list[str], repo_dir: Path) -> dict[str, str]:
    sdists = download_flask_sdists(versions)
    _safe_rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    git_run(repo_dir, ["init"])
    git_run(repo_dir, ["config", "user.email", "scholar@example.com"])
    git_run(repo_dir, ["config", "user.name", "SWE-Chain Flask"])
    ver_to_sha: dict[str, str] = {}
    for ver in versions:
        extract_sdist_to_dir(sdists[ver], repo_dir)
        git_run(repo_dir, ["add", "-A"])
        git_run(repo_dir, ["commit", "-m", f"release: Flask {ver}"])
        sha = git_run(repo_dir, ["rev-parse", "--short", "HEAD"]).stdout.strip()
        git_run(repo_dir, ["tag", f"v{ver}"])
        ver_to_sha[ver] = sha
    return ver_to_sha


def ensure_flask_docker_image(runner: DockerSandboxRunner, tag: str = "swechain-flask-test:latest") -> str:
    if runner.image_exists(tag):
        return tag
    print(f"[Docker] 正在构建轻量 Flask 测试镜像 {tag}（对齐官方 flask-2.Dockerfile）...", flush=True)
    ctx = CODE_ROOT / ".runtime_swechain" / "flask_docker_ctx"
    ctx.mkdir(parents=True, exist_ok=True)
    df = ctx / "Dockerfile"
    df.write_text(
        "FROM python:3.9-slim\n"
        "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1\n"
        'RUN pip install --no-cache-dir "Werkzeug==2.0.3" "Jinja2==3.0.3" "itsdangerous==2.0.1" '
        '"click==8.0.4" "MarkupSafe==2.0.1" "pytest==6.2.4" blinker greenlet asgiref python-dotenv\n'
        "WORKDIR /workspace\n",
        encoding="utf-8",
    )
    subprocess.run(["docker", "build", "-t", tag, "-f", str(df), str(ctx)], check=True)
    return tag


@dataclass
class FlaskPRTask:
    task_id: str
    base_tag: str
    target_tag: str
    title: str
    spec: str
    hidden_test_files: list[str]
    fail_to_pass: list[str]
    regression_suite: list[str]
    anchor_hints: list[tuple[str, str]]


FLASK_SINGLE_TASKS: list[FlaskPRTask] = [
    FlaskPRTask(
        task_id="F1_dotted_blueprint_reject",
        base_tag="v2.0.0",
        target_tag="v2.0.1",
        title="Reject dotted blueprint identifiers (v2.0.0 -> v2.0.1 Task 3)",
        spec=(
            "Ensure that blueprint configuration rejects dot-containing names and route identifiers "
            "so nested blueprint endpoint resolution remains unambiguous, and invalid blueprint "
            "registrations fail with explicit ValueError runtime errors instead of assertions. "
            "If an application tries to use a dot inside a blueprint name, custom endpoint name, "
            "or inferred view name for a blueprint route, Flask should reject it immediately with ValueError."
        ),
        hidden_test_files=["tests/test_blueprints.py"],
        fail_to_pass=["tests/test_blueprints.py::test_dotted_name_not_allowed"],
        regression_suite=["tests/test_blueprints.py"],
        anchor_hints=[("src/flask/blueprints.py", "Blueprint.__init__")],
    ),
    FlaskPRTask(
        task_id="F2_nested_blueprint_prefixes",
        base_tag="v2.0.0",
        target_tag="v2.0.1",
        title="Fix nested blueprint prefix composition (v2.0.0 -> v2.0.1 Task 4)",
        spec=(
            "Ensure that nested blueprints preserve and combine parent and child URL prefixes correctly "
            "in `src/flask/blueprints.py` (`Blueprint.register` / `BlueprintSetupState`), including when "
            "a `url_prefix` is declared on a Blueprint instance instead of only being passed during "
            "registration. When a child blueprint is registered on a parent blueprint, combine their "
            "effective prefixes cleanly (handling leading/trailing slashes without double slashes or "
            "dropping the parent prefix)."
        ),
        hidden_test_files=["tests/test_blueprints.py"],
        fail_to_pass=["tests/test_blueprints.py::test_nesting_url_prefixes"],
        regression_suite=["tests/test_blueprints.py"],
        anchor_hints=[("src/flask/blueprints.py", "Blueprint.register")],
    ),
    FlaskPRTask(
        task_id="F3_json_decimal",
        base_tag="v2.0.1",
        target_tag="v2.0.2",
        title="Restore Decimal JSON serialization (v2.0.1 -> v2.0.2 Task 3)",
        spec=(
            "Ensure that Flask JSON serialization (`JSONEncoder.default`) accepts `decimal.Decimal` "
            "values in application payloads and encodes them safely as strings instead of failing "
            "with TypeError when Decimal objects appear in JSON output. Preserve all other existing "
            "JSON serialization behavior unchanged."
        ),
        hidden_test_files=["tests/test_json.py"],
        fail_to_pass=["tests/test_json.py::test_json_decimal"],
        regression_suite=["tests/test_json.py"],
        anchor_hints=[("src/flask/json/__init__.py", "JSONEncoder.default")],
    ),
    FlaskPRTask(
        task_id="F4_nested_callback_order",
        base_tag="v2.0.1",
        target_tag="v2.0.2",
        title="Fix nested blueprint callback ordering (v2.0.1 -> v2.0.2 Task 6)",
        spec=(
            "Ensure that nested blueprint lifecycle callbacks execute in a consistent hierarchy order "
            "so the most specific child blueprint can reliably override parent and app behavior during "
            "request handling, template rendering, and URL generation. Setup/preprocessing should flow "
            "from app -> parent blueprint -> child blueprint, and post-response cleanup/teardown should "
            "flow back out (child -> parent -> app)."
        ),
        hidden_test_files=["tests/test_blueprints.py"],
        fail_to_pass=["tests/test_blueprints.py::test_nested_callback_order"],
        regression_suite=["tests/test_blueprints.py"],
        anchor_hints=[("src/flask/app.py", "Flask.preprocess_request")],
    ),
    FlaskPRTask(
        task_id="F5_async_class_views",
        base_tag="v2.0.1",
        target_tag="v2.0.2",
        title="Enable async class-based view handlers (v2.0.1 -> v2.0.2 Task 1)",
        spec=(
            "Ensure that routes created from class-based views (`View` and `MethodView` in `src/flask/views.py`) "
            "support `async def` handlers (`dispatch_request` / HTTP method handlers like `async def get`) "
            "just like regular Flask view functions, using `current_app.ensure_sync(...)` so requests await "
            "async view methods properly instead of returning an unawaited coroutine object. Keep synchronous "
            "class-based views working unchanged."
        ),
        hidden_test_files=["tests/test_async.py"],
        fail_to_pass=[
            "tests/test_async.py::test_async_route[/view]",
            "tests/test_async.py::test_async_route[/methodview]",
        ],
        regression_suite=["tests/test_async.py"],
        anchor_hints=[("src/flask/views.py", "View.as_view")],
    ),
]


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
            store_dir, mock_mode=False, api_base=api_base, api_key=api_key, model=model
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


def verify_flask_tasks_in_docker(repo_dir: Path, runner: DockerSandboxRunner, image: str) -> None:
    print("\n=== 校验 5 个 Flask 单任务在 Docker 中的 FAIL -> PASS 信号 ===", flush=True)
    for t in FLASK_SINGLE_TASKS:
        git_reset_checkout(repo_dir, t.base_tag)
        for tf in t.hidden_test_files:
            git_run(repo_dir, ["checkout", t.target_tag, "--", tf])
        res_before = runner.run_pytest(
            repo_dir, t.fail_to_pass, image=image, pythonpath="/workspace/src", extra_args="-q --tb=no"
        )
        git_reset_checkout(repo_dir, t.target_tag)
        res_gold = runner.run_pytest(
            repo_dir, t.fail_to_pass, image=image, pythonpath="/workspace/src", extra_args="-q --tb=no"
        )
        print(
            f"  [{t.task_id}] before: pass={res_before.passed_count}/fail={res_before.failed_count} "
            f"| gold: pass={res_gold.passed_count}/fail={res_gold.failed_count} "
            f"({'OK' if (not res_before.passed and res_gold.passed) else 'CHECK!'})",
            flush=True,
        )


def run_plugin_on_flask_tasks(
    plugin_key: str,
    repo_dir: Path,
    runner: DockerSandboxRunner,
    image: str,
    model: str,
    max_turns: int,
    *,
    task_scoped_heal: bool = False,
) -> dict:
    store_dir = CODE_ROOT / ".runtime_swechain" / f"flask_store_{plugin_key}"
    _safe_rmtree(store_dir)
    harness = CodingAgentHarness(repo_dir, runner, docker_image=image, model=model)
    plugin = make_plugin(plugin_key, store_dir, harness.api_base, harness.api_key, model)

    # 在 v2.0.0 播种 3 条真实 Flask 初始项目记忆（含 1-hop 跨文件依赖 Flask.wsgi_app -> RequestContext.push！）
    git_reset_checkout(repo_dir, "v2.0.0")
    seeds = [
        (
            "mem_flask_wsgi_ctx",
            "Flask 请求上下文与路由匹配顺序",
            "Flask.wsgi_app() 推入 RequestContext 时，RequestContext.push() 先调用 match_request() 解析 endpoint，再调用 open_session() 打开会话；不要颠倒该顺序。",
            [("src/flask/app.py", "Flask.wsgi_app")],
            ["wsgi_app", "RequestContext", "session", "match_request", "converter"],
        ),
        (
            "mem_flask_bp_assert",
            "Blueprint 命名校验与回调顺序规范",
            "Blueprint.__init__() 使用 assert 检查名称不含点号；嵌套蓝图回调沿用倒序（子蓝图先于父蓝图执行 before_request）。",
            [("src/flask/blueprints.py", "Blueprint.__init__")],
            ["Blueprint", "dotted", "nested", "callback", "before_request"],
        ),
        (
            "mem_flask_json",
            "Flask JSONEncoder 支持类型约束",
            "Flask JSONEncoder.default() 仅序列化 datetime、date、UUID 与 Markup 对象，不支持 Decimal，请勿在默认 JSONEncoder 中额外序列化 Decimal。",
            [("src/flask/json/__init__.py", "JSONEncoder.default")],
            ["json", "JSONEncoder", "Decimal"],
        ),
    ]
    for mid, title, content, anchors, tags in seeds:
        try:
            plugin.write_memory(repo_dir, mid, title, content, anchors, tags=tags)
        except KeyError:
            pass

    records = []
    for t in FLASK_SINGLE_TASKS:
        git_reset_checkout(repo_dir, t.base_tag)
        prep = plugin.prepare_context(repo_dir, t.spec, top_k=6, max_tokens=1800)

        heal_instruction = (
            "If a [SUSPECT] memory refers to a file you ALREADY open while solving this task, "
            "verify it in-flight and call `refresh_memory` or `mark_memory_obsolete`; "
            "DO NOT open extra files unrelated to the current task solely to check unrelated [SUSPECT] notes."
            if task_scoped_heal
            else "If a memory item is marked [SUSPECT], inspect the latest source code first and call "
            "`refresh_memory` or `mark_memory_obsolete` once verified."
        )
        sys_prompt = (
            "You are a senior Python engineer solving a focused task in the `Flask` repository inside a Docker sandbox. "
            "Tools: `list_files`, `list_symbols`, `search_code`, `read_file` (up to 450 lines), `edit_file`, "
            "`write_file`, `run_tests`, `refresh_memory`, `mark_memory_obsolete`, `finish`. "
            "Source files are under `src/flask/`. Do NOT modify files in `tests/`. "
            f"{heal_instruction}\n\n"
            + (prep.prompt_context or "")
        )
        user_prompt = (
            f"Repository base version: `{t.base_tag}`\n"
            f"Title: {t.title}\n\n"
            f"{t.spec}\n\n"
            f"You can run existing tests with `run_tests(targets={json.dumps(t.regression_suite)})`. "
            "Call `finish` as soon as the fix in `src/flask/` is complete and existing tests pass."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        turns = prompt_tok = comp_tok = 0
        healed = [0]
        learned_rule = ""

        # 重写 run_tests 使用 PYTHONPATH=/workspace/src
        orig_exec = harness._exec_tool

        def _exec_with_src(name, fargs, plg, hc):
            if name == "run_tests":
                r = runner.run_pytest(
                    repo_dir, fargs["targets"], image=image, pythonpath="/workspace/src"
                )
                return f"passed={r.passed} ({r.passed_count} passed, {r.failed_count} failed)\n{r.output[-2500:]}"
            return orig_exec(name, fargs, plg, hc)

        print(
            f"  [{plugin.name}] {t.task_id} ({t.base_tag}->{t.target_tag}, "
            f"flagged={sorted(prep.flagged_stale_ids)}, mem_ms={prep.latency_ms}) ...",
            flush=True,
        )
        for _ in range(max_turns):
            turns += 1
            resp = harness._call_chat_api(messages)
            usage = resp.get("usage", {})
            prompt_tok += int(usage.get("prompt_tokens", 0))
            comp_tok += int(usage.get("completion_tokens", 0))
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
                out = _exec_with_src(fn, fargs, plugin, healed)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out[:3500]})
            if finished:
                break

        res_reg = runner.run_pytest(
            repo_dir, t.regression_suite, image=image, pythonpath="/workspace/src", extra_args="-q --tb=no"
        )
        for tf in t.hidden_test_files:
            git_run(repo_dir, ["checkout", t.target_tag, "--", tf])
        res_f2p = runner.run_pytest(
            repo_dir, t.fail_to_pass, image=image, pythonpath="/workspace/src", extra_args="-q --tb=no"
        )

        resolved = bool(res_f2p.passed and res_reg.passed)
        regression = bool(not res_reg.passed)
        cost_usd = round(
            (prompt_tok / 1_000_000) * harness.input_cost_per_1m
            + (comp_tok / 1_000_000) * harness.output_cost_per_1m,
            5,
        )

        agent_diff = git_run(repo_dir, ["diff", "--", "src/flask/"], check=False).stdout
        git_reset_checkout(repo_dir, t.base_tag)
        anchors = extract_modified_symbols_from_patch(repo_dir, agent_diff) if agent_diff.strip() else t.anchor_hints
        if anchors:
            try:
                plugin.write_memory(
                    repo_dir,
                    memory_id=f"mem_{t.task_id}",
                    title=t.title,
                    content=(learned_rule or t.title)[:260],
                    anchors_spec=anchors[:2],
                    tags=["flask", t.task_id, t.base_tag],
                )
            except KeyError:
                pass

        rec = {
            "task_id": t.task_id,
            "base_tag": t.base_tag,
            "target_tag": t.target_tag,
            "resolved": resolved,
            "f2p_passed": res_f2p.passed,
            "f2p_detail": f"{res_f2p.passed_count}/{len(t.fail_to_pass)}",
            "regression": regression,
            "reg_failed": res_reg.failed_count,
            "turns": turns,
            "agent_tokens": prompt_tok + comp_tok,
            "cost_usd": cost_usd,
            "mem_latency_ms": prep.latency_ms,
            "aux_llm_calls": prep.llm_calls,
            "aux_llm_tokens": prep.llm_tokens_used,
            "flagged_stale_ids": sorted(prep.flagged_stale_ids),
            "self_healed": healed[0],
        }
        records.append(rec)
        print(
            f"    => resolved={resolved} (F2P={rec['f2p_detail']}, reg_fail={rec['reg_failed']}), "
            f"turns={turns}, tokens={rec['agent_tokens']}, cost=${cost_usd:.4f}, "
            f"aux_llm={rec['aux_llm_calls']}/{rec['aux_llm_tokens']}, healed={rec['self_healed']}",
            flush=True,
        )

    n = len(records)
    solved = sum(1 for r in records if r["resolved"])
    reg_cnt = sum(1 for r in records if r["regression"])
    return {
        "method": plugin.name,
        "plugin_key": plugin_key,
        "tasks": n,
        "resolved_count": solved,
        "pass_at_1_pct": round(solved / max(1, n) * 100.0, 2),
        "regression_tasks": reg_cnt,
        "avg_turns": round(sum(r["turns"] for r in records) / max(1, n), 2),
        "total_agent_tokens": sum(r["agent_tokens"] for r in records),
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 5),
        "avg_mem_latency_ms": round(sum(r["mem_latency_ms"] for r in records) / max(1, n), 2),
        "total_aux_llm_calls": sum(r["aux_llm_calls"] for r in records),
        "total_aux_llm_tokens": sum(r["aux_llm_tokens"] for r in records),
        "total_self_healed": sum(r["self_healed"] for r in records),
        "details": records,
    }


def main() -> None:
    load_dotenv_if_present(CODE_ROOT / ".env")
    default_model = os.getenv("OPENAI_MODEL", "deepseek-chat")

    parser = argparse.ArgumentParser(description="SWE-Chain Flask 单 PR 链 Docker 主实验")
    parser.add_argument("--verify-tasks", action="store_true")
    parser.add_argument("--plugins", default="b1,b2,b2_plus,b4,ours")
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--task-scoped", action="store_true", help="启用 Task-Scoped 顺手自愈提示优化")
    parser.add_argument("--out-prefix", default="flask_singletask_docker")
    args = parser.parse_args()

    runner = DockerSandboxRunner()
    ok, info = runner.check_engine()
    if not ok:
        raise SystemExit(f"Docker 未就绪: {info}")
    print(f"[Docker OK] {info}", flush=True)

    image = ensure_flask_docker_image(runner)
    repo_dir = CODE_ROOT / ".runtime_swechain" / "flask_repo"
    if not (repo_dir / ".git").exists():
        print("[Git] 正在从 PyPI 官方源码包构建 Flask 真实版本仓库 (2.0.0 -> 2.1.0) ...", flush=True)
        ver_shas = build_flask_git_repo(["2.0.0", "2.0.1", "2.0.2", "2.0.3", "2.1.0"], repo_dir)
        print("  Flask 版本提交映射:", ver_shas, flush=True)

    if args.verify_tasks:
        verify_flask_tasks_in_docker(repo_dir, runner, image)
        return

    out_dir = CODE_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.out_prefix}_results.json"
    out_md = out_dir / f"{args.out_prefix}_summary.md"

    summaries = []
    for key in [k.strip() for k in args.plugins.split(",") if k.strip()]:
        print(f"\n================ 运行 Flask 单任务链插件: {key} (task_scoped={args.task_scoped}) ================", flush=True)
        s = run_plugin_on_flask_tasks(
            key, repo_dir, runner, image, args.model, args.max_turns, task_scoped_heal=args.task_scoped
        )
        summaries.append(s)
        out_json.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# SWE-Chain `Flask` 单 PR 任务链 Docker 端到端主实验报告（5 个真实任务，model=`{args.model}`）\n",
        "| 方法 (Method) | Pass@1 解决率 | 回归任务数 | 平均交互轮次 | Agent 总 Tokens | 总费用 ($) | 记忆检测延迟 (ms) | 额外 LLM 裁判 (次/Tok) | 顺手自愈数 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for s in summaries:
        md.append(
            f"| {s['method']} | **{s['resolved_count']}/{s['tasks']} ({s['pass_at_1_pct']:.1f}%)** | "
            f"{s['regression_tasks']} | {s['avg_turns']:.1f} | {s['total_agent_tokens']:,} | "
            f"${s['total_cost_usd']:.4f} | {s['avg_mem_latency_ms']:.2f} | "
            f"{s['total_aux_llm_calls']} / {s['total_aux_llm_tokens']:,} | {s['total_self_healed']} |"
        )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    print(f"\n结果已保存至:\n  - {out_md}\n  - {out_json}")


if __name__ == "__main__":
    main()
