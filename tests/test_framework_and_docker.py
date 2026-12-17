"""实验框架与 Agent 工具链测试：覆盖 Patch 符号自动锚定、SWE-bench 数据解析与 Harness 工具自愈。"""

from __future__ import annotations

import json
from pathlib import Path

from ast_memory.agent_harness import (
    CodingAgentHarness,
    SWETaskInstance,
    extract_modified_symbols_from_patch,
)
from ast_memory.baselines import ASTSelfHealingPlugin
from ast_memory.docker_runner import DockerSandboxRunner
from ast_memory.models import MemoryStatus
from datasets.mini_chain_builder import build_mini_evolve_repo


def test_swe_task_instance_parsing() -> None:
    row = {
        "instance_id": "psf__requests-1963",
        "repo": "psf/requests",
        "base_commit": "abc1234",
        "created_at": "2014-03-17T12:00:00Z",
        "problem_statement": "Session.resolve_redirects copies original method",
        "patch": "diff --git a/requests/sessions.py b/requests/sessions.py\n",
        "test_patch": "",
        "FAIL_TO_PASS": json.dumps(["test_requests.py::test_redirect_method"]),
        "PASS_TO_PASS": json.dumps(["test_requests.py::test_basic_get"]),
    }
    task = SWETaskInstance.from_json_row(row)
    assert task.instance_id == "psf__requests-1963"
    assert task.fail_to_pass == ["test_requests.py::test_redirect_method"]
    assert task.pass_to_pass == ["test_requests.py::test_basic_get"]


def test_extract_modified_symbols_from_unified_diff(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "calc.py").write_text(
        "class Calculator:\n"
        "    def add(self, a, b):\n"
        "        return a + b\n\n"
        "    def mul(self, a, b):\n"
        "        return a * b\n",
        encoding="utf-8",
    )
    patch = (
        "diff --git a/pkg/calc.py b/pkg/calc.py\n"
        "--- a/pkg/calc.py\n"
        "+++ b/pkg/calc.py\n"
        "@@ -5,2 +5,2 @@ class Calculator:\n"
        "     def mul(self, a, b):\n"
        "-        return a * b\n"
        "+        return int(a * b)\n"
    )
    anchors = extract_modified_symbols_from_patch(repo, patch)
    assert anchors == [("pkg/calc.py", "Calculator.mul")]


def test_harness_tools_and_piggyback_self_healing(tmp_path: Path) -> None:
    repo_path, samples = build_mini_evolve_repo(tmp_path / "repo")
    runner = DockerSandboxRunner()
    harness = CodingAgentHarness(repo_path, runner)
    plugin = ASTSelfHealingPlugin(tmp_path / "store")

    # 在 Commit 1 写入记忆
    from ast_memory.agent_harness import git_reset_checkout

    git_reset_checkout(repo_path, samples[0].commit_sha)
    plugin.write_memory(
        repo_path,
        memory_id="mem_auth_lock",
        title="并发锁规范",
        content="verify_token 非线程安全，调用方需手动加锁。",
        anchors_spec=[("src/auth/manager.py", "AuthManager.verify_token")],
    )

    # 切到 Commit 4（verify_token 内部已加锁）
    git_reset_checkout(repo_path, samples[3].commit_sha)
    prep = plugin.prepare_context(repo_path, "verify_token thread safety")
    assert "mem_auth_lock" in prep.demoted_ids
    assert "[历史参考 - 待核实 | SUSPECT]" in prep.prompt_context

    # 模拟 Agent 通过工具链读文件并调用 refresh_memory 顺手自愈
    healed = [0]
    code_view = harness._exec_tool(
        "read_file", {"path": "src/auth/manager.py", "start_line": 1, "end_line": 30}, plugin, healed
    )
    assert "self._lock" in code_view

    msg = harness._exec_tool(
        "refresh_memory",
        {
            "memory_id": "mem_auth_lock",
            "updated_content": "AuthManager.verify_token 内部已加锁，线程安全。",
        },
        plugin,
        healed,
    )
    assert "True" in msg
    assert healed[0] == 1
    assert plugin.store.get("mem_auth_lock").status == MemoryStatus.VERIFIED
