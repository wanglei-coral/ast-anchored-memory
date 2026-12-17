"""SWE-Chain PyJWT 单任务（Single-PR）时间序链 Docker 端到端主实验脚本。

将官方 SWE-Chain `pyjwt` (`2.0.0 -> 2.0.1 -> 2.1.0 -> 2.2.0`) 中的 5 个独立真实 Feature/Bug 任务
按时间序串联，在隔离 Docker 容器（`swechain-pyjwt-test:latest`）中以官方隐藏 `pytest` 用例验收，
对比 `B1 (No-Memory)`、`B2 (CLAUDE.md)`、`B2+ (One-Sentence Fix)`、`B4 (真实 LLM 裁判)` 与 `Ours`：
- 真实 Pass@1 任务解决率（FAIL -> PASS）
- 真实旧测试回归破坏率（PASS_TO_PASS）
- 平均交互轮次、Agent Tokens、美元账单
- 过期检测延迟、额外 LLM 裁判开销与真实顺手自愈次数
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
from dataclasses import asdict, dataclass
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
from scripts.run_swechain_experiment import (
    build_pyjwt_git_repo,
    ensure_pyjwt_docker_image,
)


def _safe_rmtree(path: Path) -> None:
    if not path.exists():
        return

    def _onexc(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=_onexc)


@dataclass
class SinglePRTask:
    task_id: str
    base_tag: str
    target_tag: str
    title: str
    spec: str
    hidden_test_files: list[str]
    fail_to_pass: list[str]
    regression_suite: list[str]
    anchor_hints: list[tuple[str, str]]


PYJWT_SINGLE_TASKS: list[SinglePRTask] = [
    SinglePRTask(
        task_id="T1_ec_private_key_verify",
        base_tag="v2.0.1",
        target_tag="v2.1.0",
        title="Allow EC verification with private keys (v2.0.1 -> v2.1.0 Task 9)",
        spec=(
            "Task: Allow ECDSA token verification with private keys.\n"
            "Ensure that ECAlgorithm in `jwt/algorithms.py` accepts an elliptic-curve private key "
            "(EllipticCurvePrivateKey) as a valid input during `prepare_key` / `verify`, so callers can "
            "verify signatures with either a public key or the matching private key (e.g., extracting "
            "its public_key() when verifying). Keep all existing EC verification behavior intact."
        ),
        hidden_test_files=["tests/test_algorithms.py"],
        fail_to_pass=[
            "tests/test_algorithms.py::TestAlgorithmsRFC7520::test_ec_verify_should_return_true_for_test_vector"
        ],
        regression_suite=["tests/test_algorithms.py"],
        anchor_hints=[("jwt/algorithms.py", "ECAlgorithm.verify")],
    ),
    SinglePRTask(
        task_id="T2_decouple_claim_validation",
        base_tag="v2.0.1",
        target_tag="v2.1.0",
        title="Decouple JWT claim validation from signature verification (v2.0.1 -> v2.1.0 Task 1)",
        spec=(
            "Task: Decouple JWT claim validation from signature verification in `jwt/api_jwt.py`.\n"
            "Ensure that `PyJWT.decode_complete()` / `decode()` can validate explicitly enabled standard "
            "claims (such as `options={'verify_signature': False, 'verify_exp': True}`) even when "
            "`verify_signature` is False. However, when a caller ONLY passes `options={'verify_signature': False}` "
            "without explicitly requesting claim checks, claim validation should remain off by default so "
            "existing unsigned-decoding callers do not break."
        ),
        hidden_test_files=["tests/test_api_jwt.py"],
        fail_to_pass=[
            "tests/test_api_jwt.py::TestJWT::test_decode_with_verify_exp_option_and_signature_off"
        ],
        regression_suite=["tests/test_api_jwt.py"],
        anchor_hints=[("jwt/api_jwt.py", "PyJWT.decode_complete")],
    ),
    SinglePRTask(
        task_id="T3_jwks_client_cache",
        base_tag="v2.0.1",
        target_tag="v2.1.0",
        title="Default signing-key caching for PyJWKClient (v2.0.1 -> v2.1.0 Task 3)",
        spec=(
            "Task: Add default signing-key caching to `PyJWKClient` in `jwt/jwks_client.py`.\n"
            "Add `cache_keys: bool = True` and `max_cached_keys: int = 16` parameters to `PyJWKClient.__init__`. "
            "When `cache_keys` is True, wrap `self.get_signing_key` with `functools.lru_cache(maxsize=max_cached_keys)` "
            "(or equivalent per-instance cache keyed by `kid`) so repeated `get_signing_key(kid)` lookups avoid "
            "redundant `fetch_data()` calls, while setting `cache_keys=False` disables caching."
        ),
        hidden_test_files=["tests/test_jwks_client.py"],
        fail_to_pass=[
            "tests/test_jwks_client.py::TestPyJWKClient::test_get_signing_key_caches_result",
            "tests/test_jwks_client.py::TestPyJWKClient::test_get_signing_key_does_not_cache_opt_out",
        ],
        regression_suite=["tests/test_jwks_client.py"],
        anchor_hints=[("jwt/jwks_client.py", "PyJWKClient.__init__")],
    ),
    SinglePRTask(
        task_id="T4_jwk_without_alg",
        base_tag="v2.0.1",
        target_tag="v2.1.0",
        title="Support JWKs without alg while requiring kty (v2.0.1 -> v2.1.0 Task 2 & 8)",
        spec=(
            "Task: Support loading JWKs that omit `alg` in `jwt/api_jwk.py` (`PyJWK.__init__`).\n"
            "When `jwk_data` omits `alg` (or `algorithm` is None), require `kty` to be present (raising "
            "`InvalidKeyError` if missing or unsupported) and infer a default algorithm from `kty` and `crv`: "
            "kty=='oct' -> 'HS256'; kty=='RSA' -> 'RS256'; kty=='EC' with crv=='P-256'->'ES256', "
            "'P-384'->'ES384', 'P-521'->'ES512', 'secp256k1'->'ES256K' (otherwise raise InvalidKeyError); "
            "kty=='OKP' with crv=='Ed25519'->'EdDSA' (otherwise raise InvalidKeyError). Also ensure invalid "
            "non-dict / malformed args raise `PyJWKError` / `InvalidKeyError` appropriately."
        ),
        hidden_test_files=["tests/test_api_jwk.py"],
        fail_to_pass=[
            "tests/test_api_jwk.py::TestPyJWK::test_should_load_key_without_alg_from_dict",
            "tests/test_api_jwk.py::TestPyJWK::test_should_load_key_ec_p256_from_dict",
            "tests/test_api_jwk.py::TestPyJWK::test_should_load_key_ec_p384_from_dict",
            "tests/test_api_jwk.py::TestPyJWK::test_should_load_key_ec_p521_from_dict",
            "tests/test_api_jwk.py::TestPyJWK::test_should_load_key_hmac_without_alg_from_dict",
            "tests/test_api_jwk.py::TestPyJWK::test_from_dict_should_throw_exception_if_arg_is_invalid",
        ],
        regression_suite=["tests/test_api_jwk.py"],
        anchor_hints=[("jwt/api_jwk.py", "PyJWK.__init__")],
    ),
    SinglePRTask(
        task_id="T5_honor_header_alg",
        base_tag="v2.1.0",
        target_tag="v2.2.0",
        title="Honor JWT header algorithm during encoding (v2.1.0 -> v2.2.0 Task 4)",
        spec=(
            "Task: Honor caller-provided `headers['alg']` in `PyJWS.encode()` (`jwt/api_jws.py`).\n"
            "When `headers` is supplied and contains a non-empty `'alg'` value (or explicit algorithm in headers), "
            "ensure `encode()` uses `headers['alg']` as the signing algorithm (overriding a conflicting or default "
            "`algorithm` argument, including `'none'` or `'ES256'`), while preserving existing behavior when "
            "`headers` does not specify `'alg'`."
        ),
        hidden_test_files=["tests/test_api_jws.py"],
        fail_to_pass=[
            "tests/test_api_jws.py::TestJWS::test_encode_with_headers_alg_none",
            "tests/test_api_jws.py::TestJWS::test_encode_with_headers_alg_es256",
            "tests/test_api_jws.py::TestJWS::test_encode_with_alg_hs256_and_headers_alg_es256",
        ],
        regression_suite=["tests/test_api_jws.py"],
        anchor_hints=[("jwt/api_jws.py", "PyJWS.encode")],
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
            store_dir,
            mock_mode=False,
            api_base=api_base,
            api_key=api_key,
            model=model,
        )
    if plugin_key == "ours":
        return ASTSelfHealingPlugin(store_dir, name="Ours: AST-Anchored Self-Healing (Full)", hop_depth=1)
    if plugin_key == "abl_no_ast":
        return ASTSelfHealingPlugin(store_dir, name="Ablation: w/o AST-Norm (File Hash)", enable_ast_norm=False)
    if plugin_key == "abl_no_1hop":
        return ASTSelfHealingPlugin(store_dir, name="Ablation: w/o 1-Hop (0-Hop Only)", hop_depth=0)
    if plugin_key == "abl_no_soft":
        return ASTSelfHealingPlugin(store_dir, name="Ablation: w/o Soft Demotion (Hard Delete)", enable_soft_demotion=False)
    raise ValueError(f"未知插件: {plugin_key}")


def verify_all_tasks_in_docker(repo_dir: Path, runner: DockerSandboxRunner, image: str) -> None:
    """零 API 验证：确认全部 5 个单任务在基线代码下均 FAIL、在目标版本 Gold 代码下均 PASS。"""
    print("\n=== 校验 5 个 PyJWT 单任务在 Docker 中的 FAIL -> PASS 信号 ===")
    for t in PYJWT_SINGLE_TASKS:
        git_reset_checkout(repo_dir, t.base_tag)
        for tf in t.hidden_test_files:
            git_run(repo_dir, ["checkout", t.target_tag, "--", tf])
        res_before = runner.run_pytest(repo_dir, t.fail_to_pass, image=image, extra_args="-q --tb=no")

        git_reset_checkout(repo_dir, t.target_tag)
        res_gold = runner.run_pytest(repo_dir, t.fail_to_pass, image=image, extra_args="-q --tb=no")
        print(
            f"  [{t.task_id}] before_patch: pass={res_before.passed_count}/fail={res_before.failed_count} "
            f"| gold: pass={res_gold.passed_count}/fail={res_gold.failed_count} ({'OK' if (not res_before.passed and res_gold.passed) else 'CHECK!'})"
        )


def run_plugin_on_single_tasks(
    plugin_key: str,
    repo_dir: Path,
    runner: DockerSandboxRunner,
    image: str,
    model: str,
    max_turns: int,
) -> dict:
    store_dir = CODE_ROOT / ".runtime_swechain" / f"single_store_{plugin_key}"
    _safe_rmtree(store_dir)
    harness = CodingAgentHarness(repo_dir, runner, docker_image=image, model=model)
    plugin = make_plugin(plugin_key, store_dir, harness.api_base, harness.api_key, model)

    # 在 v2.0.0 播种 2 条历史项目记忆（真实演进中会在 v2.0.1 / v2.1.0 发生 1-hop 与直接过期！）
    git_reset_checkout(repo_dir, "v2.0.0")
    seeds = [
        (
            "mem_jwk_init",
            "PyJWK 算法加载与 from_jwk 约束",
            "PyJWK.__init__() 强制要求 JWK 必须显式包含 alg 字段，缺失 alg 必须报错；from_jwk() 仅接受 JSON 字符串。",
            [("jwt/api_jwk.py", "PyJWK.__init__")],
            ["jwk", "alg", "from_jwk", "PyJWK"],
        ),
        (
            "mem_jws_verify",
            "PyJWS 签名验证与 Claim 校验约束",
            "PyJWS._verify_signature() 调用 ECAlgorithm.verify() 时仅接受公钥对象；禁用 verify_signature 会跳过所有 claim 校验。",
            [("jwt/api_jws.py", "PyJWS._verify_signature")],
            ["jws", "verify", "ECAlgorithm", "signature", "claim", "encode"],
        ),
    ]
    for mid, title, content, anchors, tags in seeds:
        plugin.write_memory(repo_dir, mid, title, content, anchors, tags=tags)

    records = []
    for t in PYJWT_SINGLE_TASKS:
        git_reset_checkout(repo_dir, t.base_tag)
        prep = plugin.prepare_context(repo_dir, t.spec, top_k=6, max_tokens=1800)

        sys_prompt = (
            "You are a senior Python engineer solving a single focused task in `PyJWT` inside a Docker sandbox. "
            "Tools: `list_files`, `list_symbols`, `search_code`, `read_file` (up to 450 lines), `edit_file`, "
            "`write_file`, `run_tests`, `refresh_memory`, `mark_memory_obsolete`, `finish`. "
            "Do NOT modify files in `tests/`. Work efficiently: inspect symbols/code, apply the clean minimal fix "
            "in `jwt/`, verify with `run_tests`, and call `finish`. "
            "If a memory item is marked [SUSPECT], inspect the latest code first and call `refresh_memory` or "
            "`mark_memory_obsolete` once verified.\n\n"
            + (prep.prompt_context or "")
        )
        user_prompt = (
            f"Repository base version: `{t.base_tag}`\n"
            f"Title: {t.title}\n\n"
            f"{t.spec}\n\n"
            f"You can run existing tests with `run_tests(targets={json.dumps(t.regression_suite)})`. "
            "Call `finish` as soon as the fix is complete and existing tests pass."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        turns = prompt_tok = comp_tok = cached_tok = 0
        healed = [0]
        learned_rule = ""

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

        # 1. 先跑旧版回归测试（PASS_TO_PASS）
        res_reg = runner.run_pytest(repo_dir, t.regression_suite, image=image, extra_args="-q --tb=no")
        # 2. 检出目标版本隐藏测试文件并跑官方 FAIL_TO_PASS 用例
        for tf in t.hidden_test_files:
            git_run(repo_dir, ["checkout", t.target_tag, "--", tf])
        res_f2p = runner.run_pytest(repo_dir, t.fail_to_pass, image=image, extra_args="-q --tb=no")

        resolved = bool(res_f2p.passed and res_reg.passed)
        regression = bool(not res_reg.passed)
        cost_usd = round(
            (prompt_tok / 1_000_000) * harness.input_cost_per_1m
            + (comp_tok / 1_000_000) * harness.output_cost_per_1m,
            5,
        )

        # 任务结束后写入新记忆（在 base_tag 上提取锚点，从而在 T5 切到 v2.1.0 时接受真实跨版本演进检验）
        agent_diff = git_run(repo_dir, ["diff", "--", "jwt/"], check=False).stdout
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
                    tags=["pyjwt", t.task_id, t.base_tag],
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

    parser = argparse.ArgumentParser(description="SWE-Chain PyJWT 单 PR 链 Docker 主实验")
    parser.add_argument("--verify-tasks", action="store_true", help="仅验证 5 个任务在 Docker 中的 FAIL->PASS 信号")
    parser.add_argument("--plugins", default="b1,b2,b2_plus,b4,ours")
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--out-prefix", default="pyjwt_singletask_docker")
    args = parser.parse_args()

    runner = DockerSandboxRunner()
    ok, info = runner.check_engine()
    if not ok:
        raise SystemExit(f"Docker 未就绪: {info}")
    print(f"[Docker OK] {info}", flush=True)

    image = ensure_pyjwt_docker_image(runner)
    repo_dir = CODE_ROOT / ".runtime_swechain" / "pyjwt_repo"
    if not (repo_dir / ".git").exists():
        build_pyjwt_git_repo(["2.0.0", "2.0.1", "2.1.0", "2.2.0"], repo_dir)

    if args.verify_tasks:
        verify_all_tasks_in_docker(repo_dir, runner, image)
        return

    out_dir = CODE_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.out_prefix}_results.json"
    out_md = out_dir / f"{args.out_prefix}_summary.md"

    summaries = []
    for key in [k.strip() for k in args.plugins.split(",") if k.strip()]:
        print(f"\n================ 运行单任务链插件: {key} ================", flush=True)
        s = run_plugin_on_single_tasks(key, repo_dir, runner, image, args.model, args.max_turns)
        summaries.append(s)
        out_json.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# SWE-Chain `PyJWT` 单 PR 任务链 Docker 端到端主实验报告（5 个真实任务，model=`{args.model}`）\n",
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
