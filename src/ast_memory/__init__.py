"""AST-Anchored Self-Healing Memory 核心包。"""

from .agent_harness import (
    AgentTaskOutcome,
    CodingAgentHarness,
    SWETaskInstance,
    extract_modified_symbols_from_patch,
)
from .ast_anchor import (
    build_repo_symbol_index,
    parse_python_symbols,
    resolve_1hop_callees,
    resolve_khop_callees,
)
from .baselines import (
    ASTSelfHealingPlugin,
    BaseMemoryPlugin,
    LLMAdjudicatorPlugin,
    NaiveAppendPlugin,
    NoMemoryPlugin,
    OneSentenceFixPlugin,
    SimpleRAGPlugin,
)
from .docker_runner import DockerExecResult, DockerSandboxRunner, TestRunResult
from .evaluator import ChainBenchmarkEvaluator, ChainTaskSample, PluginBenchmarkResult
from .git_tracker import GitChangeTracker
from .memory_store import MemoryStore
from .models import (
    ChangeHitType,
    MemoryItem,
    MemoryStatus,
    StalenessFinding,
    StalenessReport,
    SymbolAnchor,
    SymbolInfo,
)

__all__ = [
    "ASTSelfHealingPlugin",
    "BaseMemoryPlugin",
    "ChainBenchmarkEvaluator",
    "ChainTaskSample",
    "ChangeHitType",
    "GitChangeTracker",
    "LLMAdjudicatorPlugin",
    "MemoryItem",
    "MemoryStatus",
    "MemoryStore",
    "NaiveAppendPlugin",
    "NoMemoryPlugin",
    "PluginBenchmarkResult",
    "SimpleRAGPlugin",
    "StalenessFinding",
    "StalenessReport",
    "SymbolAnchor",
    "SymbolInfo",
    "build_repo_symbol_index",
    "parse_python_symbols",
    "resolve_1hop_callees",
]
