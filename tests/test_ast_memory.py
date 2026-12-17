"""核心单元测试：覆盖 AST 归一化、完整限定名、1-hop 调用图、Git diff 传播与软降级自愈。"""

from __future__ import annotations

from pathlib import Path

from ast_memory.ast_anchor import parse_python_symbols, resolve_1hop_callees
from ast_memory.baselines import ASTSelfHealingPlugin, LLMAdjudicatorPlugin, NaiveAppendPlugin
from ast_memory.evaluator import ChainBenchmarkEvaluator
from ast_memory.models import ChangeHitType, MemoryStatus
from datasets.mini_chain_builder import build_mini_evolve_repo


def test_ast_normalization_ignores_comments_docstrings_and_whitespace() -> None:
    code_v1 = """
class Auth:
    def verify(self, token):
        if not token:
            return False
        return True
"""
    code_v2 = """
# top level comment
class Auth:
    \"\"\"Auth class doc.\"\"\"

    def verify( self, token ):
        \"\"\"Docstring added.\"\"\"
        # inline comment
        if not token:
            return False

        return True
"""
    s1 = parse_python_symbols(code_v1, "auth.py")
    s2 = parse_python_symbols(code_v2, "auth.py")
    assert "auth.py::Auth.verify" in s1
    assert s1["auth.py::Auth.verify"].ast_hash == s2["auth.py::Auth.verify"].ast_hash
    assert s1["auth.py::Auth.verify"].raw_hash != s2["auth.py::Auth.verify"].raw_hash


def test_ast_normalization_detects_logic_change() -> None:
    code_v1 = "def check(x):\n    return x > 0\n"
    code_v2 = "def check(x):\n    return x >= 0\n"
    s1 = parse_python_symbols(code_v1, "m.py")
    s2 = parse_python_symbols(code_v2, "m.py")
    assert s1["m.py::check"].ast_hash != s2["m.py::check"].ast_hash


def test_qualified_name_distinguishes_same_method_names() -> None:
    code = """
class A:
    def run(self):
        return 1

class B:
    def run(self):
        return 2
"""
    syms = parse_python_symbols(code, "runners.py")
    assert "runners.py::A.run" in syms
    assert "runners.py::B.run" in syms
    assert syms["runners.py::A.run"].ast_hash != syms["runners.py::B.run"].ast_hash


def test_1hop_callee_resolution_across_files() -> None:
    inv_code = "def validate_inventory(item):\n    return True\n"
    proc_code = "def process_order(item):\n    return validate_inventory(item)\n"
    idx = {}
    idx.update(parse_python_symbols(inv_code, "inventory.py"))
    idx.update(parse_python_symbols(proc_code, "processor.py"))

    callees = resolve_1hop_callees(idx["processor.py::process_order"], idx)
    assert "inventory.py::validate_inventory" in callees


def test_full_mini_chain_ours_beats_baselines_and_ablations(tmp_path: Path) -> None:
    repo_path, samples = build_mini_evolve_repo(tmp_path / "repo")
    evaluator = ChainBenchmarkEvaluator(repo_path)

    # 1. Ours 完整版：零误杀、零漏杀、零盲注、零额外 LLM 调用、完成 2 次顺手自愈
    ours = ASTSelfHealingPlugin(tmp_path / "store_ours")
    res_ours = evaluator.evaluate_plugin(ours, samples)
    assert res_ours.precision == 1.0
    assert res_ours.recall == 1.0
    assert res_ours.false_positive_rate == 0.0
    assert res_ours.false_negative_rate == 0.0
    assert res_ours.blind_stale_injections == 0
    assert res_ours.self_healed_count == 2
    assert res_ours.total_llm_calls == 0

    # 2. Naive Append (CLAUDE.md)：完全不检测过期，出现盲注风险
    naive = NaiveAppendPlugin(tmp_path / "store_naive")
    res_naive = evaluator.evaluate_plugin(naive, samples)
    assert res_naive.recall == 0.0
    assert res_naive.blind_stale_injections == 2

    # 3. Ablation w/o AST-Norm：注释和无关函数改动触发大量误杀
    no_ast = ASTSelfHealingPlugin(tmp_path / "store_no_ast", enable_ast_norm=False)
    res_no_ast = evaluator.evaluate_plugin(no_ast, samples)
    assert res_no_ast.false_positive_rate > 0.0

    # 4. Ablation w/o 1-Hop：漏掉跨文件底层依赖变更
    no_1hop = ASTSelfHealingPlugin(tmp_path / "store_no_1hop", enable_1hop=False)
    res_no_1hop = evaluator.evaluate_plugin(no_1hop, samples)
    assert res_no_1hop.false_negative_rate > 0.0
    assert res_no_1hop.blind_stale_injections >= 1

    # 5. Ablation w/o Soft Demotion：硬删除无法顺手自愈
    hard_del = ASTSelfHealingPlugin(tmp_path / "store_hard_del", enable_soft_demotion=False)
    res_hard_del = evaluator.evaluate_plugin(hard_del, samples)
    assert res_hard_del.self_healed_count == 0
    assert hard_del.store.get("mem_auth_lock").status == MemoryStatus.OBSOLETE

    # 6. LLM Adjudicator Mock：存在额外 LLM 调用和 Token 消耗，且无法跨文件感知 1-hop 变更
    llm_adj = LLMAdjudicatorPlugin(tmp_path / "store_llm", mock_mode=True)
    res_llm = evaluator.evaluate_plugin(llm_adj, samples)
    assert res_llm.total_llm_calls > 0
    assert res_llm.total_llm_tokens > 0
    assert res_llm.false_negative_rate > 0.0


def test_working_tree_uncommitted_edits_detected_without_commit(tmp_path: Path) -> None:
    """去掉 ..HEAD 后，即使 HEAD 未推进，本地未提交的直接改动与 1-hop 改动也必须被捕获。"""
    import subprocess
    from ast_memory.git_tracker import GitChangeTracker
    from ast_memory.memory_store import MemoryStore

    repo_path = tmp_path / "repo_wt"
    repo_path.mkdir()
    (repo_path / "inventory.py").write_text("def validate_inventory(item):\n    return item > 0\n", encoding="utf-8")
    (repo_path / "orders.py").write_text(
        "from inventory import validate_inventory\n\nclass OrderService:\n    def process_order(self, item):\n        return validate_inventory(item)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=str(repo_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(repo_path), check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_path), check=True, capture_output=True)

    tracker = GitChangeTracker(repo_path)
    store = MemoryStore(tmp_path / "store_wt")

    head_sha = tracker.get_head_commit()
    anchor_order = tracker.create_anchor("orders.py", "OrderService.process_order")
    assert anchor_order.raw_hash
    assert anchor_order.callee_raw_hashes

    mem = store.add_memory(
        memory_id="mem_wt_1hop",
        title="Order inventory invariant",
        content="process_order relies on validate_inventory",
        anchors=[anchor_order],
        commit_sha=head_sha,
    )

    # 1. 无未提交改动：应命中 0 次
    rep0 = tracker.check_staleness([mem])
    assert rep0.flagged_memory_ids == set()

    # 2. 仅修改 1-hop 被调用文件中的注释（未 commit）：AST 归一化应保持零误报
    inv_path = repo_path / "inventory.py"
    orig_inv = inv_path.read_text(encoding="utf-8")
    inv_path.write_text("# uncommitted comment only\n" + orig_inv, encoding="utf-8")
    rep1 = tracker.check_staleness([mem])
    assert rep1.flagged_memory_ids == set()

    # 3. 修改 1-hop 被调用文件的真实逻辑（仍未 commit，HEAD 不变）：应检出 INDIRECT_1HOP_HIT
    inv_path.write_text("def validate_inventory(item):\n    return item >= 10\n", encoding="utf-8")
    rep2 = tracker.check_staleness([mem])
    assert "mem_wt_1hop" in rep2.flagged_memory_ids
    assert mem.status == MemoryStatus.SUSPECT
    assert mem.hit_type == ChangeHitType.INDIRECT_1HOP_HIT


def test_non_git_workspace_fallback_with_raw_hash_fast_path(tmp_path: Path) -> None:
    """无 .git 目录下应自动回退至 raw_hash 预筛 + Tree-sitter 归一化精判，零报错且零误报。"""
    from ast_memory.git_tracker import GitChangeTracker
    from ast_memory.memory_store import MemoryStore

    plain_dir = tmp_path / "plain_project"
    plain_dir.mkdir()
    (plain_dir / "helper.py").write_text("def calc(x):\n    return x + 1\n", encoding="utf-8")
    (plain_dir / "service.py").write_text("from helper import calc\n\ndef run(x):\n    return calc(x)\n", encoding="utf-8")

    tracker = GitChangeTracker(plain_dir)
    assert tracker.is_git_repo() is False
    assert tracker.get_head_commit() == ""

    anchor = tracker.create_anchor("service.py", "run")
    store = MemoryStore(tmp_path / "store_plain")
    mem = store.add_memory(
        memory_id="mem_plain",
        title="Service calc rule",
        content="run delegates to calc",
        anchors=[anchor],
        commit_sha="",
    )

    # 1. 文件字节未变：raw_hash 快速路径直接跳过
    assert tracker.check_staleness([mem]).flagged_memory_ids == set()

    # 2. 仅加注释：raw_hash 变化但归一化 AST 不变 -> 零误报
    (plain_dir / "helper.py").write_text("# doc comment\ndef calc(x):\n    return x + 1\n", encoding="utf-8")
    assert tracker.check_staleness([mem]).flagged_memory_ids == set()

    # 3. 改逻辑：捕获 1-hop 依赖变更并软降级
    (plain_dir / "helper.py").write_text("def calc(x):\n    return x * 2\n", encoding="utf-8")
    rep = tracker.check_staleness([mem])
    assert "mem_plain" in rep.flagged_memory_ids
    assert mem.status == MemoryStatus.SUSPECT
    assert mem.hit_type == ChangeHitType.INDIRECT_1HOP_HIT
