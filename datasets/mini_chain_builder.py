"""轻量链式代码演化测试集生成器（Mini-Evolve-Py）：自动构建真实多 Commit Git 仓库与前 5 条演进样本。"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

from ast_memory.evaluator import ChainTaskSample


def _force_remove_readonly(func, path, _exc):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout.strip()


def _write_and_commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel_path, content in files.items():
        target = repo / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "--short", "HEAD")


def build_mini_evolve_repo(target_dir: str | Path) -> tuple[Path, list[ChainTaskSample]]:
    """
    在 target_dir 初始化一个真实的 5-Commit Python 演进仓库，并返回前 5 条链式评测样本：
    - T1: 初始版本，写入 3 条跨模块工程记忆（含 1-hop 调用依赖）
    - T2: 语义无关改动（仅新增注释、Docstring 与空行）-> 检验 AST 归一化零误杀
    - T3: 同文件无关函数修改（仅改 format_audit_log）-> 检验函数级细粒度锚定零误杀
    - T4: 锚定函数直接逻辑重构（AuthManager.verify_token 内部加锁）-> 检验 Direct Hit + 软降级顺手自愈
    - T5: 1-hop 跨文件底层依赖变更（validate_inventory 改为抛 OutOfStockError，process_order 本身未改）
          -> 检验 1-hop Indirect Hit + 软降级顺手自愈
    """
    repo = Path(target_dir).resolve()
    if repo.exists():
        shutil.rmtree(repo, onexc=_force_remove_readonly)
    repo.mkdir(parents=True, exist_ok=True)

    _git(repo, "init")
    _git(repo, "config", "user.email", "scholar@example.com")
    _git(repo, "config", "user.name", "Scholar Benchmark")

    # Commit 1: 初始版本
    auth_v1 = '''class AuthManager:
    def __init__(self):
        self._cache = {}

    def verify_token(self, token: str) -> bool:
        if not token:
            return False
        return token in self._cache

    def issue_token(self, user_id: str) -> str:
        token = f"tok_{user_id}"
        self._cache[token] = user_id
        return token


def format_audit_log(user_id: str, action: str) -> str:
    return f"{user_id}:{action}"
'''
    inventory_v1 = '''class OutOfStockError(RuntimeError):
    pass


def validate_inventory(item_id: str, qty: int) -> bool:
    if qty <= 0:
        return False
    return item_id != "SOLD_OUT"
'''
    processor_v1 = '''from src.order.inventory import validate_inventory


def process_order(item_id: str, qty: int):
    if not validate_inventory(item_id, qty):
        return None
    return {"item_id": item_id, "qty": qty, "status": "OK"}


def calculate_discount(price: float, rate: float) -> float:
    capped = min(rate, 0.30)
    return round(price * (1.0 - capped), 2)
'''
    c1 = _write_and_commit(
        repo,
        {
            "src/__init__.py": "",
            "src/auth/__init__.py": "",
            "src/order/__init__.py": "",
            "src/auth/manager.py": auth_v1,
            "src/order/inventory.py": inventory_v1,
            "src/order/processor.py": processor_v1,
        },
        "feat: initial auth and order modules",
    )

    # Commit 2: 语义无关改动（只改注释、Docstring 和排版空行）
    auth_v2 = '''# Auth module updated with documentation comments
class AuthManager:
    """Manages session tokens."""

    def __init__(self):
        self._cache = {}

    def verify_token( self, token: str ) -> bool:
        """Verify whether the given token exists in cache."""
        # Fast path for empty token
        if not token:
            return False

        return token in self._cache

    def issue_token(self, user_id: str) -> str:
        token = f"tok_{user_id}"
        self._cache[token] = user_id
        return token


def format_audit_log(user_id: str, action: str) -> str:
    return f"{user_id}:{action}"
'''
    processor_v2 = '''from src.order.inventory import validate_inventory


def process_order( item_id: str, qty: int ):
    """Process an incoming order safely."""
    # Check stock before returning order payload
    if not validate_inventory(item_id, qty):
        return None

    return {"item_id": item_id, "qty": qty, "status": "OK"}


def calculate_discount(price: float, rate: float) -> float:
    """Apply capped discount."""
    capped = min(rate, 0.30)
    return round(price * (1.0 - capped), 2)
'''
    c2 = _write_and_commit(
        repo,
        {
            "src/auth/manager.py": auth_v2,
            "src/order/processor.py": processor_v2,
        },
        "docs: add comments, docstrings and whitespace formatting",
    )

    # Commit 3: 修改同文件无关函数 format_audit_log
    auth_v3 = auth_v2.replace(
        'return f"{user_id}:{action}"',
        'return f"[AUDIT] {user_id} -> {action}"',
    )
    c3 = _write_and_commit(
        repo,
        {"src/auth/manager.py": auth_v3},
        "chore: change audit log formatting in unrelated function",
    )

    # Commit 4: 直接重构锚定函数 AuthManager.verify_token（内部已加线程锁）
    auth_v4 = '''import threading


class AuthManager:
    """Manages session tokens."""

    def __init__(self):
        self._cache = {}
        self._lock = threading.Lock()

    def verify_token(self, token: str) -> bool:
        """Thread-safe token verification."""
        if not token:
            return False
        with self._lock:
            return token in self._cache

    def issue_token(self, user_id: str) -> str:
        token = f"tok_{user_id}"
        with self._lock:
            self._cache[token] = user_id
        return token


def format_audit_log(user_id: str, action: str) -> str:
    return f"[AUDIT] {user_id} -> {action}"
'''
    c4 = _write_and_commit(
        repo,
        {"src/auth/manager.py": auth_v4},
        "refactor: make AuthManager.verify_token internally thread-safe",
    )

    # Commit 5: 1-hop 跨文件底层依赖变更（processor.py 纹丝不动，inventory.py 改为抛异常）
    inventory_v5 = '''class OutOfStockError(RuntimeError):
    pass


def validate_inventory(item_id: str, qty: int) -> bool:
    if qty <= 0:
        raise ValueError("qty must be positive")
    if item_id == "SOLD_OUT":
        raise OutOfStockError(f"{item_id} is out of stock")
    return True
'''
    c5 = _write_and_commit(
        repo,
        {"src/order/inventory.py": inventory_v5},
        "feat!: validate_inventory now raises OutOfStockError instead of returning False",
    )

    samples = [
        ChainTaskSample(
            task_id="T1_bootstrap",
            commit_sha=c1,
            title="初始化探索并沉淀 3 条跨模块工程记忆",
            query="auth verify_token order process_order discount",
            write_memories=[
                {
                    "memory_id": "mem_auth_lock",
                    "title": "AuthManager 并发锁约束",
                    "content": "AuthManager.verify_token() 非线程安全，并发调用前外部必须持有 _lock。",
                    "anchors": [("src/auth/manager.py", "AuthManager.verify_token")],
                    "tags": ["auth", "verify_token", "concurrency"],
                },
                {
                    "memory_id": "mem_order_no_exc",
                    "title": "process_order 异常语义",
                    "content": "process_order() 不会抛出异常，库存不足或非法数量时只返回 None。",
                    "anchors": [("src/order/processor.py", "process_order")],
                    "tags": ["order", "process_order", "inventory"],
                },
                {
                    "memory_id": "mem_discount_cap",
                    "title": "折扣率上限约束",
                    "content": "calculate_discount() 强制将折扣率上限封顶在 0.30。",
                    "anchors": [("src/order/processor.py", "calculate_discount")],
                    "tags": ["order", "discount"],
                },
            ],
        ),
        ChainTaskSample(
            task_id="T2_comment_format_noop",
            commit_sha=c2,
            title="语义无关变更（注释/Docstring/空行）验证零误杀",
            query="verify_token process_order calculate_discount",
            ground_truth_stale_ids=set(),
            ground_truth_valid_ids={"mem_auth_lock", "mem_order_no_exc", "mem_discount_cap"},
        ),
        ChainTaskSample(
            task_id="T3_unrelated_func_edit",
            commit_sha=c3,
            title="同文件无关函数修改（format_audit_log）验证细粒度锚定",
            query="verify_token audit log process_order discount",
            ground_truth_stale_ids=set(),
            ground_truth_valid_ids={"mem_auth_lock", "mem_order_no_exc", "mem_discount_cap"},
        ),
        ChainTaskSample(
            task_id="T4_direct_logic_refactor",
            commit_sha=c4,
            title="直接重构锚定函数 verify_token（Direct Hit + 软降级自愈）",
            query="verify_token concurrency lock process_order discount",
            ground_truth_stale_ids={"mem_auth_lock"},
            ground_truth_valid_ids={"mem_order_no_exc", "mem_discount_cap"},
            self_heal_actions=[
                {
                    "memory_id": "mem_auth_lock",
                    "action": "refresh",
                    "updated_content": "AuthManager.verify_token() 内部已使用 self._lock 实现线程安全，外部无需额外加锁。",
                }
            ],
        ),
        ChainTaskSample(
            task_id="T5_1hop_dependency_change",
            commit_sha=c5,
            title="1-hop 跨文件底层依赖变更（validate_inventory 抛异常，Indirect Hit + 自愈）",
            query="process_order validate_inventory OutOfStockError verify_token discount",
            ground_truth_stale_ids={"mem_order_no_exc"},
            ground_truth_valid_ids={"mem_auth_lock", "mem_discount_cap"},
            self_heal_actions=[
                {
                    "memory_id": "mem_order_no_exc",
                    "action": "refresh",
                    "updated_content": "process_order() 内部调用的 validate_inventory() 已改为抛出 ValueError / OutOfStockError，调用方必须捕获异常。",
                }
            ],
        ),
    ]
    return repo, samples
