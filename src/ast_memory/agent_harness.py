"""端到端 Coding Agent + 记忆插件 + Docker 沙箱链式实验框架。

支持两种运行模式：
1. 真实 LLM Tool-Calling Agent 模式（兼容 DeepSeek / OpenAI API）：
   智能体在每个任务中通过工具阅读源码、编辑补丁、在 Docker 中跑 pytest，
   并可在看到 [SUSPECT] 软降级提示后主动调用 refresh_memory / mark_memory_obsolete 完成顺手自愈。
2. 真实仓库演化离线验证模式（Zero-API Real-Repo Probe）：
   直接基于 SWE-bench Lite 真实历史 Commit 与官方 Patch/Test Patch，
   验证“数据集加载 -> Git 切换 -> AST 锚定 -> 跨 Commit 过期传播 -> Docker 单元测试”全链路可用性与机制收益。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def load_dotenv_if_present(env_path: str | Path | None = None) -> None:
    """加载本地 .env 文件（自动兼容 code/.env 与工作区根目录 .env、UTF-8 BOM 及常见变量别名）。"""
    repo_code_root = Path(__file__).resolve().parents[2]
    candidates = [
        *( [Path(env_path)] if env_path else [] ),
        Path.cwd() / ".env",
        repo_code_root / ".env",
        repo_code_root.parent / ".env",
    ]
    seen: set[Path] = set()
    for p in candidates:
        rp = p.resolve()
        if rp in seen or not rp.exists() or not rp.is_file():
            continue
        seen.add(rp)
        for raw_line in rp.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v and not os.environ.get(k):
                os.environ[k] = v

    # 兼容常见别名（如 DEEPSEEK_API_KEY / API_KEY / API_BASE）
    if not os.environ.get("OPENAI_API_KEY"):
        for alias in ("DEEPSEEK_API_KEY", "API_KEY", "LLM_API_KEY"):
            if os.environ.get(alias):
                os.environ["OPENAI_API_KEY"] = os.environ[alias]
                break
    if not os.environ.get("OPENAI_API_BASE"):
        for alias in ("DEEPSEEK_API_BASE", "API_BASE", "LLM_API_BASE", "BASE_URL"):
            if os.environ.get(alias):
                os.environ["OPENAI_API_BASE"] = os.environ[alias]
                break

from .ast_anchor import build_repo_symbol_index, parse_python_symbols, resolve_1hop_callees
from .baselines import BaseMemoryPlugin, PreparedMemoryContext
from .docker_runner import DockerSandboxRunner, TestRunResult
from .models import MemoryStatus


@dataclass
class SWETaskInstance:
    """标准 SWE-bench Lite / SWE-Chain 单个任务实例。"""

    instance_id: str
    repo: str
    base_commit: str
    created_at: str
    problem_statement: str
    patch: str = ""
    test_patch: str = ""
    fail_to_pass: list[str] = field(default_factory=list)
    pass_to_pass: list[str] = field(default_factory=list)
    version: str = ""

    @classmethod
    def from_json_row(cls, row: dict[str, Any]) -> SWETaskInstance:
        def _parse_list(val: Any) -> list[str]:
            if isinstance(val, list):
                return [str(x) for x in val]
            if isinstance(val, str) and val.strip():
                try:
                    parsed = json.loads(val)
                    if isinstance(parsed, list):
                        return [str(x) for x in parsed]
                except json.JSONDecodeError:
                    return [val]
            return []

        return cls(
            instance_id=str(row["instance_id"]),
            repo=str(row["repo"]),
            base_commit=str(row["base_commit"]),
            created_at=str(row.get("created_at", "")),
            problem_statement=str(row.get("problem_statement", "")),
            patch=str(row.get("patch", "")),
            test_patch=str(row.get("test_patch", "")),
            fail_to_pass=_parse_list(row.get("FAIL_TO_PASS", [])),
            pass_to_pass=_parse_list(row.get("PASS_TO_PASS", [])),
            version=str(row.get("version", "")),
        )


@dataclass
class AgentTaskOutcome:
    """单个真实仓库任务的端到端评测结果记录。"""

    instance_id: str
    base_commit: str
    plugin_name: str
    mode: str
    resolved: bool
    fail_to_pass_passed: bool
    pass_to_pass_passed: bool
    regression: bool
    turns: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_usd: float
    memory_latency_ms: float
    aux_llm_calls: int
    aux_llm_tokens: int
    flagged_stale_ids: list[str] = field(default_factory=list)
    demoted_ids: list[str] = field(default_factory=list)
    self_healed_count: int = 0
    memories_written: int = 0
    docker_elapsed_ms: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$", re.MULTILINE)
_DIFF_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def extract_modified_symbols_from_patch(
    repo_path: str | Path,
    patch_text: str,
) -> list[tuple[str, str]]:
    """从标准 unified diff 中解析出受影响的 Python 文件与函数/方法完整限定名（用于自动锚定）。"""
    repo = Path(repo_path).resolve()
    anchors: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    current_file: str | None = None
    file_changed_lines: dict[str, set[int]] = {}

    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip().replace("\\", "/")
            if current_file.endswith(".py"):
                file_changed_lines.setdefault(current_file, set())
            else:
                current_file = None
        elif line.startswith("@@") and current_file is not None:
            m = _DIFF_HUNK_RE.match(line)
            if m:
                # 使用旧文件行号定位 base_commit 中的函数（在应用补丁前）
                old_start = int(m.group(1))
                old_cnt = int(m.group(2)) if m.group(2) is not None else 1
                for ln in range(old_start, old_start + max(1, old_cnt)):
                    file_changed_lines[current_file].add(ln)

    for rel_file, lines in file_changed_lines.items():
        abs_file = repo / rel_file
        if not abs_file.exists():
            continue
        code = abs_file.read_text(encoding="utf-8", errors="replace")
        syms = parse_python_symbols(code, rel_file)
        # 优先匹配函数/方法（跳过最外层 class 以保持细粒度）
        func_syms = [s for s in syms.values() if s.symbol_type in ("function", "method")]
        matched = False
        for s in func_syms:
            if any(s.start_line <= ln <= s.end_line for ln in lines):
                pair = (rel_file, s.qualified_name)
                if pair not in seen:
                    seen.add(pair)
                    anchors.append(pair)
                    matched = True
        if not matched and syms:
            first_sym = next(iter(syms.values()))
            pair = (rel_file, first_sym.qualified_name)
            if pair not in seen:
                seen.add(pair)
                anchors.append(pair)
    return anchors


def git_run(repo_path: Path, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def git_reset_checkout(repo_path: Path, commit_sha: str) -> None:
    """干净重置并切换到指定历史提交。"""
    git_run(repo_path, ["reset", "--hard", "HEAD"], check=False)
    git_run(repo_path, ["clean", "-fd"], check=False)
    git_run(repo_path, ["checkout", "--quiet", "--force", commit_sha], check=True)


def git_apply_patch(repo_path: Path, patch_text: str) -> tuple[bool, str]:
    """向当前工作区应用 unified diff 补丁。"""
    if not patch_text.strip():
        return True, ""
    proc = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.returncode == 0, (proc.stderr or proc.stdout).strip()


# --- 真实 LLM Tool-Calling Coding Agent（OpenAI / DeepSeek 兼容）---

AGENT_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a relative subdirectory in the repository.",
            "parameters": {
                "type": "object",
                "properties": {"subdir": {"type": "string", "default": ""}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of lines from a repository file (up to 450 lines per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 400},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_symbols",
            "description": "List all Python classes/functions/methods with line ranges in a file using Tree-sitter.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search for a literal substring across Python files in the repository.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "max_hits": {"type": "integer", "default": 20}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in an existing repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in the repository with full text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest inside the Docker sandbox on given test targets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "targets": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["targets"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refresh_memory",
            "description": "Piggyback self-healing: after verifying source code, refresh a SUSPECT memory back to VERIFIED (optionally updating its rule text).",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string"},
                    "updated_content": {"type": "string"},
                },
                "required": ["memory_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_memory_obsolete",
            "description": "Piggyback self-healing: archive a SUSPECT memory confirmed to be obsolete.",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["memory_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Signal that the issue fix is complete and summarize the key codebase invariant learned.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "learned_rule": {"type": "string"},
                },
                "required": ["summary"],
            },
        },
    },
]


class CodingAgentHarness:
    """统一链式评测框架：把真实仓库、Docker 沙箱、记忆插件与 LLM Agent 串联成闭环。"""

    def __init__(
        self,
        repo_path: str | Path,
        docker_runner: DockerSandboxRunner,
        *,
        docker_image: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str = "deepseek-chat",
        input_cost_per_1m: float = 0.27,
        output_cost_per_1m: float = 1.10,
    ) -> None:
        load_dotenv_if_present()
        self.repo_path = Path(repo_path).resolve()
        self.docker = docker_runner
        self.docker_image = docker_image or docker_runner.image
        self.api_base = (api_base or os.getenv("OPENAI_API_BASE", "https://api.deepseek.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model = model
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m

    def _exec_tool(
        self,
        name: str,
        args: dict[str, Any],
        plugin: BaseMemoryPlugin,
        healed_counter: list[int],
    ) -> str:
        if name == "list_files":
            sub = (self.repo_path / args.get("subdir", "")).resolve()
            if not sub.exists():
                return "Directory not found."
            files = [
                str(p.relative_to(self.repo_path)).replace("\\", "/")
                for p in sorted(sub.rglob("*.py"))[:120]
            ]
            return "\n".join(files) or "(no .py files)"

        if name == "read_file":
            p = (self.repo_path / args["path"]).resolve()
            if not p.exists():
                return f"File not found: {args['path']}"
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            s = max(1, int(args.get("start_line", 1)))
            e = min(len(lines), int(args.get("end_line", s + 399)), s + 449)
            header = f"[{args['path']} lines {s}-{e} / total {len(lines)}]\n"
            return header + "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1))

        if name == "list_symbols":
            p = (self.repo_path / args["path"]).resolve()
            if not p.exists():
                return f"File not found: {args['path']}"
            code = p.read_text(encoding="utf-8", errors="replace")
            syms = parse_python_symbols(code, args["path"])
            rows = [
                f"{s.qualified_name} ({s.symbol_type}, L{s.start_line}-L{s.end_line})"
                for s in sorted(syms.values(), key=lambda x: x.start_line)
            ]
            return "\n".join(rows) or "(no symbols)"

        if name == "search_code":
            q = args["query"]
            max_hits = int(args.get("max_hits", 20))
            hits: list[str] = []
            for p in sorted(self.repo_path.rglob("*.py")):
                if ".git" in p.parts:
                    continue
                text = p.read_text(encoding="utf-8", errors="replace")
                for ln, line in enumerate(text.splitlines(), start=1):
                    if q in line:
                        rel = str(p.relative_to(self.repo_path)).replace("\\", "/")
                        hits.append(f"{rel}:{ln}: {line.strip()}")
                        if len(hits) >= max_hits:
                            return "\n".join(hits)
            return "\n".join(hits) or "No matches."

        if name == "edit_file":
            p = (self.repo_path / args["path"]).resolve()
            if not p.exists():
                return f"File not found: {args['path']}"
            content = p.read_text(encoding="utf-8", errors="replace")
            old_str = args["old_str"]
            if old_str not in content:
                return "Error: old_str not found in file."
            if content.count(old_str) > 1:
                return "Error: old_str matched multiple times; provide more context."
            p.write_text(content.replace(old_str, args["new_str"], 1), encoding="utf-8")
            return f"Successfully edited {args['path']}."

        if name == "write_file":
            p = (self.repo_path / args["path"]).resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(args["content"], encoding="utf-8")
            return f"Successfully wrote {args['path']}."

        if name == "run_tests":
            res = self.docker.run_pytest(self.repo_path, args["targets"], image=self.docker_image)
            return f"passed={res.passed} ({res.passed_count} passed, {res.failed_count} failed)\n{res.output[-2500:]}"

        if name == "refresh_memory":
            ok = plugin.self_heal(
                self.repo_path,
                args["memory_id"],
                action="refresh",
                updated_content=args.get("updated_content"),
            )
            if ok:
                healed_counter[0] += 1
            return f"refresh_memory({args['memory_id']}) -> {ok}"

        if name == "mark_memory_obsolete":
            ok = plugin.self_heal(
                self.repo_path,
                args["memory_id"],
                action="obsolete",
                reason=args.get("reason", ""),
            )
            if ok:
                healed_counter[0] += 1
            return f"mark_memory_obsolete({args['memory_id']}) -> {ok}"

        return f"Unknown tool: {name}"

    def _call_chat_api(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "tools": AGENT_TOOLS_SCHEMA,
                "tool_choice": "auto",
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    last_err = exc
                    continue
                raise RuntimeError(
                    f"LLM API 请求失败 (HTTP {exc.code}) [{self.api_base}/chat/completions, model={self.model}]: {err_body[:600]}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"LLM API 重试 3 次仍失败: {last_err}")

    def evaluate_tests_in_docker(
        self,
        task: SWETaskInstance,
        *,
        pass_to_pass_limit: int = 10,
    ) -> tuple[TestRunResult, TestRunResult | None]:
        """在 Docker 沙箱中应用测试补丁并运行 FAIL_TO_PASS 与抽样 PASS_TO_PASS 用例。"""
        if task.test_patch.strip():
            git_apply_patch(self.repo_path, task.test_patch)
        f2p = self.docker.run_pytest(
            self.repo_path,
            task.fail_to_pass,
            image=self.docker_image,
        )
        p2p: TestRunResult | None = None
        if task.pass_to_pass:
            subset = task.pass_to_pass[:pass_to_pass_limit]
            p2p = self.docker.run_pytest(
                self.repo_path,
                subset,
                image=self.docker_image,
            )
        return f2p, p2p

    def run_task_with_llm(
        self,
        task: SWETaskInstance,
        plugin: BaseMemoryPlugin,
        *,
        max_turns: int = 15,
        top_k: int = 5,
        max_memory_tokens: int = 1500,
    ) -> AgentTaskOutcome:
        """真实 LLM API 端到端求解单个 SWE-bench 任务并跑 Docker 隐藏测试。"""
        if not self.api_key:
            raise RuntimeError("未检测到 OPENAI_API_KEY，无法运行 llm_agent 模式。")

        git_reset_checkout(self.repo_path, task.base_commit)
        prep: PreparedMemoryContext = plugin.prepare_context(
            self.repo_path,
            task.problem_statement,
            top_k=top_k,
            max_tokens=max_memory_tokens,
        )

        sys_prompt = (
            "You are an expert software engineering agent fixing an issue in a Python repository. "
            "Use the provided tools to inspect files, edit code, and run tests. "
            "If any memory item is marked [SUSPECT], inspect the latest source code first and call "
            "`refresh_memory` or `mark_memory_obsolete` once verified.\n\n"
            + (prep.prompt_context or "")
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Issue ({task.instance_id}):\n{task.problem_statement}"},
        ]

        turns = 0
        prompt_tok = completion_tok = cached_tok = 0
        healed_counter = [0]
        learned_rule = ""

        for _ in range(max_turns):
            turns += 1
            resp = self._call_chat_api(messages)
            usage = resp.get("usage", {})
            prompt_tok += int(usage.get("prompt_tokens", 0))
            completion_tok += int(usage.get("completion_tokens", 0))
            cached_tok += int(
                usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
                or usage.get("prompt_cache_hit_tokens", 0)
            )
            msg = resp["choices"][0]["message"]
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break

            done = False
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"].get("arguments") or "{}")
                if fn_name == "finish":
                    learned_rule = fn_args.get("learned_rule") or fn_args.get("summary", "")
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "Finished."})
                    done = True
                    break
                tool_out = self._exec_tool(fn_name, fn_args, plugin, healed_counter)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_out[:4000]})
            if done:
                break

        # 导出智能体补丁并在 Docker 中跑隐藏测试
        agent_patch = git_run(self.repo_path, ["diff"], check=False).stdout
        f2p, p2p = self.evaluate_tests_in_docker(task)
        p2p_ok = p2p.passed if p2p is not None else True
        resolved = bool(f2p.passed and p2p_ok)
        regression = bool(p2p is not None and not p2p.passed)

        # 任务完成后写入带 AST 锚定的新经验记忆
        written = 0
        if agent_patch.strip():
            # 在 base_commit 状态提取被修改的符号锚点
            git_reset_checkout(self.repo_path, task.base_commit)
            anchors = extract_modified_symbols_from_patch(self.repo_path, agent_patch)
            if anchors:
                plugin.write_memory(
                    self.repo_path,
                    memory_id=f"mem_{task.instance_id}",
                    title=f"{task.instance_id} 修复经验",
                    content=learned_rule or f"Resolved {task.instance_id} modifying {', '.join(s for _, s in anchors[:3])}.",
                    anchors_spec=anchors[:3],
                    tags=[task.repo, task.instance_id],
                )
                written = 1

        cost_usd = round(
            (prompt_tok / 1_000_000) * self.input_cost_per_1m
            + (completion_tok / 1_000_000) * self.output_cost_per_1m,
            6,
        )
        return AgentTaskOutcome(
            instance_id=task.instance_id,
            base_commit=task.base_commit,
            plugin_name=plugin.name,
            mode="llm_agent",
            resolved=resolved,
            fail_to_pass_passed=f2p.passed,
            pass_to_pass_passed=p2p_ok,
            regression=regression,
            turns=turns,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
            cached_tokens=cached_tok,
            cost_usd=cost_usd,
            memory_latency_ms=prep.latency_ms,
            aux_llm_calls=prep.llm_calls,
            aux_llm_tokens=prep.llm_tokens_used,
            flagged_stale_ids=sorted(prep.flagged_stale_ids),
            demoted_ids=sorted(prep.demoted_ids),
            self_healed_count=healed_counter[0],
            memories_written=written,
            docker_elapsed_ms=f2p.elapsed_ms + (p2p.elapsed_ms if p2p else 0.0),
        )
