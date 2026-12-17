# AST-Anchored Self-Healing Memory

Core implementation and evaluation scripts for:

> **Keeping Persistent Agent Memory Fresh in Evolving Codebases: AST-Anchored Staleness Propagation and Soft Demotion**
>
> Xinfa Cong, Lei Wang, Zhen Zhang, Guangxu Zhang, Bingtao Zhang

## Overview

**AST-Anchored Self-Healing Memory** (`ast_memory`) is a lightweight, training-free, zero-LLM memory lifecycle layer for long-horizon coding agents. It binds unstructured file-backed project memories (`MEMORY.md` / `memories.json`) to Tree-sitter AST-normalized symbol hashes and 1-hop static callee snapshots, verifies Top-$k$ retrieved memories on CPU via working-tree `git diff` and a byte-level `raw_hash` fast-path, and replaces destructive deletion with non-destructive **Soft Demotion** (**VERIFIED** $\leftrightarrow$ **SUSPECT** $\to$ **OBSOLETE**) and **Task-Scoped Piggyback** self-healing.

## Repository Structure

```text
ast-anchored-memory/
├── src/ast_memory/                 # Core prototype package
│   ├── models.py                   # Data structures, status & hit-type enums
│   ├── ast_anchor.py               # Tree-sitter AST normalization & 3-tier 1-hop resolution
│   ├── git_tracker.py              # Working-tree git diff, non-Git fallback & raw_hash fast-path
│   ├── memory_store.py             # Dual-view persistence (memories.json <-> MEMORY.md)
│   ├── baselines.py                # Ours (Full / Task-Scoped / Ablations) & B1/B2/B2+/B3/B4
│   ├── agent_harness.py            # ReAct tool-calling agent harness
│   ├── docker_runner.py            # Isolated Docker test runner (--network none)
│   └── evaluator.py                # Micro-benchmark evaluation metrics
├── datasets/
│   └── mini_chain_builder.py       # Deterministic Mini-Evolve-Py 5-commit generator
├── scripts/
│   ├── run_mini_benchmark.py       # Controlled Mini-Evolve-Py benchmark ($0, no Docker)
│   ├── run_empirical_study.py      # 5-library 80-release empirical evolution study ($0)
│   ├── run_swechain_experiment.py  # Shared SWE-Chain PyJWT utilities
│   ├── run_pyjwt_singletask_chain.py  # SWE-Chain PyJWT Docker 5-task chain + ablations
│   └── run_flask_singletask_chain.py  # SWE-Chain Flask Docker 5-task chain
├── tests/
│   ├── test_ast_memory.py          # Core AST, 1-hop, working-tree & non-Git unit tests (7 tests)
│   └── test_framework_and_docker.py # Patch auto-anchoring & piggyback tool tests (3 tests)
├── pyproject.toml
├── requirements.txt
└── .env.example
```

> **Note:** Third-party benchmark repositories and datasets are **not** bundled in this repository. Follow the instructions below to download them into the expected local directories.

## 1. Environment Setup

### Prerequisites
* Python 3.10+
* Git (available on `PATH`)
* Docker Desktop / Docker Engine (required **only** for the PyJWT and Flask end-to-end Docker experiments)

### Install Dependencies

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

## 2. Dataset Acquisition & Directory Placement

Third-party datasets are required only for the **5-library empirical study** and the **PyJWT / Flask Docker benchmarks** (unit tests and `Mini-Evolve-Py` require no external downloads).

Create the target folders and clone the two official upstream repositories from the project root:

```bash
# 1. Official SWE-Chain repository (provides release metadata & oracle specs for flask, pyjwt, jinja2, attrs)
mkdir -p datasets/raw
git clone https://github.com/CUHK-ARISE/SWE-Chain.git datasets/raw/swe_chain

# 2. Official requests repository (used for the 5th library in the empirical evolution study)
mkdir -p .repos
git clone https://github.com/psf/requests.git .repos/psf_requests
```

Expected local directory layout after downloading:

```text
ast-anchored-memory/
├── datasets/
│   └── raw/
│       └── swe_chain/              # Cloned from https://github.com/CUHK-ARISE/SWE-Chain
│           ├── metadata/
│           └── oracle/
└── .repos/
    ├── psf_requests/               # Cloned from https://github.com/psf/requests
    ├── pypi_cache/                 # Auto-populated on first run (flask, pyjwt, jinja2, attrs)
    └── pypi_sdist/                 # Auto-populated on first run (PyJWT & Flask Docker chains)
```

> Historical source distributions for `flask` (`https://github.com/pallets/flask`), `pyjwt` (`https://github.com/jpadilla/pyjwt`), `jinja2` (`https://github.com/pallets/jinja`), and `attrs` (`https://github.com/python-attrs/attrs`) are automatically fetched from PyPI into `.repos/pypi_cache/` and `.repos/pypi_sdist/` when running the scripts.

## 3. Running Experiments

### Step A: Unit Tests (10 Tests; No API Key, No Docker, No Dataset Needed)

```bash
pytest
```

### Step B: Controlled Micro-Benchmark (`Mini-Evolve-Py`, $0 LLM Cost, No Docker)

Automatically builds the 5-commit synthetic Git repository and evaluates all detectors (`B2`, `B3`, `B4`, `Ours`, and ablations):

```bash
python scripts/run_mini_benchmark.py
```

### Step C: 5-Library Empirical Evolution Study (80 Releases, 24,067 Checks, $0 LLM Cost)

Requires `datasets/raw/swe_chain` and `.repos/psf_requests` (from Section 2):

```bash
python scripts/run_empirical_study.py
```

### Step D: End-to-End Docker Benchmarks (`SWE-Chain PyJWT` & `Flask`)

1. Start Docker and configure your OpenAI-compatible LLM credentials:

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_BASE and OPENAI_API_KEY (default model: deepseek-chat)
```

2. (Optional) Verify that all 10 tasks fail hidden tests before patching and pass on official release code inside Docker:

```bash
python scripts/run_pyjwt_singletask_chain.py --verify-tasks
python scripts/run_flask_singletask_chain.py --verify-tasks
```

3. Run main comparisons and ablations:

```bash
# PyJWT main comparison (B1, B2, B2+, B4, Ours)
python scripts/run_pyjwt_singletask_chain.py --plugins b1,b2,b2_plus,b4,ours --model deepseek-chat --max-turns 16

# PyJWT component ablations (w/o AST-Norm, w/o 1-Hop, w/o Soft Demotion)
python scripts/run_pyjwt_singletask_chain.py --plugins ours_no_ast,ours_no_1hop,ours_no_soft --model deepseek-chat --max-turns 16 --out-prefix pyjwt_ablation

# Flask main comparison (B1, B2, B2+, B4, Ours Unscoped)
python scripts/run_flask_singletask_chain.py --plugins b1,b2,b2_plus,b4,ours --model deepseek-chat --max-turns 16

# Flask Task-Scoped Piggyback Self-Healing (recommended default for large repos)
python scripts/run_flask_singletask_chain.py --plugins ours --task-scoped --model deepseek-chat --max-turns 16 --out-prefix flask_taskscoped_docker
```

Outputs are written to `results/` as structured JSON logs and Markdown summaries.
