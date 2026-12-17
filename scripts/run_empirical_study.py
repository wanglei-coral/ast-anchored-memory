"""论文核心实证研究脚本（Contribution 1 + 0/1/2-Hop 敏感性分析）：

无需 GitHub 访问、零 LLM API 费用，基于：
- 4 个 SWE-Chain 官方轻量纯 Python 包（flask、pyjwt、jinja2、attrs，直接从 PyPI 获取精确历史版本包，与 SWE-Chain packages.yaml 完全一致）
- 1 个本地已克隆的 SWE-bench Lite 真实仓库（psf/requests 的 v2.23.0 -> v2.34.2 连续版本链）

共计 5 个真实开源 Python 仓库、70+ 次连续版本跃迁，定量测量：
1. 文件级哈希过度误杀率（File-Level Over-Invalidation）：文件变了但锚定函数逻辑未变的比例；
2. AST 归一化语义无关变更去噪（Comment / Docstring / Whitespace No-Op Filtering）；
3. 0-Hop vs. 1-Hop vs. 2-Hop 依赖传播帕累托权衡曲线；
4. 纯 Tree-sitter 增量解析延迟（ms）vs. LLM 裁判（B4）在相同变动源码上的 Token 开销；
5. 自动挖掘真实跨文件 1-Hop 依赖变更案例（直接用于论文 Section 5.4 Case Study）。
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))
sys.path.insert(0, str(CODE_ROOT))

from ast_memory.ast_anchor import parse_python_symbols, resolve_khop_callees
from ast_memory.memory_store import estimate_tokens

PYPI_TARGETS = [
    {
        "name": "flask",
        "pypi_pkg": "Flask",
        "oracle_dir": "flask_2.0.0_to_2.3.3",
        "pkg_prefixes": ("flask/", "src/flask/"),
    },
    {
        "name": "pyjwt",
        "pypi_pkg": "PyJWT",
        "oracle_dir": "pyjwt_2.0.0_to_2.12.1",
        "pkg_prefixes": ("jwt/",),
    },
    {
        "name": "jinja2",
        "pypi_pkg": "Jinja2",
        "oracle_dir": "jinja2_2.8_to_2.10.3",
        "pkg_prefixes": ("jinja2/", "src/jinja2/"),
    },
    {
        "name": "attrs",
        "pypi_pkg": "attrs",
        "oracle_dir": "attrs_21.3.0_to_26.1.0",
        "pkg_prefixes": ("attr/", "attrs/", "src/attr/", "src/attrs/"),
    },
]


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def version_sort_key(ver: str) -> tuple:
    parts = []
    for seg in ver.lstrip("v").split("."):
        try:
            parts.append((0, int(seg)))
        except ValueError:
            parts.append((1, seg))
    return tuple(parts)


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "ast-memory-scholar/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_cached(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ast-memory-scholar/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def _extract_py_files_from_archive(archive_path: Path, prefixes: tuple[str, ...]) -> dict[str, str]:
    """从 .whl (zip) 或 .tar.gz 中提取核心包 .py 源码并统一相对路径。"""
    files: dict[str, str] = {}
    name_lower = archive_path.name.lower()

    def _normalize_member(member_name: str) -> str | None:
        norm = member_name.replace("\\", "/").lstrip("./")
        if not norm.endswith(".py"):
            return None
        # 去掉 sdist 顶层目录（如 Flask-2.0.0/src/flask/app.py -> src/flask/app.py）
        parts = norm.split("/")
        for idx in range(len(parts)):
            sub = "/".join(parts[idx:])
            for pref in prefixes:
                if sub.startswith(pref):
                    # 统一去掉可选的 src/ 前缀以便跨版本对齐路径
                    clean = sub[4:] if sub.startswith("src/") else sub
                    if "/tests/" in f"/{clean}" or clean.startswith("tests/"):
                        return None
                    return clean
        return None

    if name_lower.endswith(".whl") or name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = _normalize_member(info.filename)
                if rel:
                    files[rel] = zf.read(info).decode("utf-8", errors="replace")
    elif name_lower.endswith(".tar.gz") or name_lower.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                rel = _normalize_member(member.name)
                if rel:
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        files[rel] = fobj.read().decode("utf-8", errors="replace")
    return files


def load_pypi_version_snapshots(cfg: dict) -> list[tuple[str, dict[str, str]]]:
    """按 SWE-Chain 官方版本列表从 PyPI 加载各版本 .py 源码快照。"""
    oracle_root = CODE_ROOT / "datasets" / "raw" / "swe_chain" / "oracle" / cfg["oracle_dir"]
    versions = sorted([d.name for d in oracle_root.iterdir() if d.is_dir()], key=version_sort_key)

    meta = _fetch_json(f"https://pypi.org/pypi/{cfg['pypi_pkg']}/json")
    releases = meta.get("releases", {})
    cache_dir = CODE_ROOT / ".repos" / "pypi_cache" / cfg["name"]

    snapshots: list[tuple[str, dict[str, str]]] = []
    for ver in versions:
        # 兼容如 jinja2 '2.8' vs '2.8.0'
        rel_files = releases.get(ver) or releases.get(f"{ver}.0") or []
        if not rel_files:
            continue
        # 优先选纯 Python wheel（下载极快且无顶层目录干扰），其次选 sdist
        chosen = None
        for rf in rel_files:
            if rf.get("packagetype") == "bdist_wheel":
                chosen = rf
                break
        if chosen is None:
            for rf in rel_files:
                if rf.get("packagetype") == "sdist":
                    chosen = rf
                    break
        if chosen is None:
            continue
        local_arch = _download_cached(chosen["url"], cache_dir / chosen["filename"])
        py_files = _extract_py_files_from_archive(local_arch, cfg["pkg_prefixes"])
        if py_files:
            snapshots.append((ver, py_files))
    return snapshots


def load_local_requests_snapshots() -> list[tuple[str, dict[str, str]]]:
    """从本地已克隆的 psf/requests 仓库加载 v2.23.0 -> v2.34.2 连续版本源码快照。"""
    repo = CODE_ROOT / ".repos" / "psf_requests"
    if not (repo / ".git").exists():
        return []
    out = subprocess.run(
        ["git", "tag", "--sort=v:refname"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    tags = [
        t.strip()
        for t in out.splitlines()
        if t.strip().startswith("v2.") and "dev" not in t and version_sort_key(t.strip()) >= version_sort_key("v2.23.0")
    ]
    snapshots: list[tuple[str, dict[str, str]]] = []
    for tag in tags:
        subprocess.run(
            ["git", "checkout", "--quiet", "--force", tag],
            cwd=str(repo),
            check=True,
            capture_output=True,
        )
        py_files: dict[str, str] = {}
        for base in ("src/requests", "requests"):
            p_base = repo / base
            if p_base.exists():
                for py_f in sorted(p_base.rglob("*.py")):
                    rel = "requests/" + str(py_f.relative_to(p_base)).replace("\\", "/")
                    py_files[rel] = py_f.read_text(encoding="utf-8", errors="replace")
                break
        if py_files:
            snapshots.append((tag, py_files))
    return snapshots


def analyze_snapshots(pkg_name: str, snapshots: list[tuple[str, dict[str, str]]]) -> dict:
    """对连续版本源码快照序列执行完整实证统计。"""
    def _build_index(py_files: dict[str, str]) -> dict:
        idx = {}
        for rel, text in py_files.items():
            syms = parse_python_symbols(text, rel, ignore_docstring=True)
            for k, s in syms.items():
                if s.symbol_type in ("function", "method"):
                    idx[k] = s
        return idx

    transitions = 0
    total_symbol_checks = 0
    file_level_flagged = 0
    raw_symbol_flagged = 0
    ast_direct_flagged = 0
    indirect_1hop_flagged = 0
    indirect_2hop_extra = 0
    pure_ast_times_ms: list[float] = []
    changed_files_llm_tokens = 0
    case_examples: list[dict] = []

    prev_ver, prev_files = snapshots[0]
    prev_hashes = {k: _sha16(v) for k, v in prev_files.items()}
    prev_idx = _build_index(prev_files)

    for curr_ver, curr_files in snapshots[1:]:
        curr_hashes = {k: _sha16(v) for k, v in curr_files.items()}
        changed_files = {
            f
            for f in (set(prev_files.keys()) | set(curr_files.keys()))
            if prev_hashes.get(f) != curr_hashes.get(f)
        }
        transitions += 1

        # 实测：仅对 changed_files 执行增量 Tree-sitter 解析的纯 CPU 耗时
        t0 = time.perf_counter()
        curr_idx = dict(prev_idx)
        for cf in changed_files:
            # 移除旧符号并增量重解析变动文件
            for old_k in [k for k in curr_idx if k.startswith(f"{cf}::")]:
                del curr_idx[old_k]
            if cf in curr_files:
                syms = parse_python_symbols(curr_files[cf], cf, ignore_docstring=True)
                for k, s in syms.items():
                    if s.symbol_type in ("function", "method"):
                        curr_idx[k] = s
        pure_ast_times_ms.append((time.perf_counter() - t0) * 1000.0)

        changed_files_llm_tokens += sum(
            estimate_tokens(curr_files[cf]) for cf in changed_files if cf in curr_files
        )

        # 逐符号检验（模拟锚定于 prev_ver 的经验记忆在 curr_ver 的过期检测表现）
        for sym_key, old_sym in prev_idx.items():
            total_symbol_checks += 1
            if old_sym.file_path in changed_files:
                file_level_flagged += 1

            curr_sym = curr_idx.get(sym_key)
            if curr_sym is None:
                raw_symbol_flagged += 1
                ast_direct_flagged += 1
                continue

            if curr_sym.raw_hash != old_sym.raw_hash:
                raw_symbol_flagged += 1

            if curr_sym.ast_hash != old_sym.ast_hash:
                ast_direct_flagged += 1
                continue

            # 本符号 AST 未变 -> 检验 1-Hop 与 2-Hop
            callees_1 = resolve_khop_callees(old_sym, prev_idx, max_hops=1)
            hit_1_keys = []
            for ck, old_c in callees_1.items():
                if old_c.file_path not in changed_files:
                    continue
                new_c = curr_idx.get(ck)
                if new_c is None or new_c.ast_hash != old_c.ast_hash:
                    hit_1_keys.append(ck)

            if hit_1_keys:
                indirect_1hop_flagged += 1
                cross_hits = [ck for ck in hit_1_keys if ck.split("::", 1)[0] != old_sym.file_path]
                if cross_hits and len(case_examples) < 5:
                    case_examples.append(
                        {
                            "package": pkg_name,
                            "transition": f"{prev_ver} -> {curr_ver}",
                            "anchored_symbol": sym_key,
                            "changed_1hop_callees": cross_hits[:3],
                        }
                    )
                continue

            callees_2 = resolve_khop_callees(old_sym, prev_idx, max_hops=2)
            for ck, old_c in callees_2.items():
                if ck in callees_1 or old_c.file_path not in changed_files:
                    continue
                new_c = curr_idx.get(ck)
                if new_c is None or new_c.ast_hash != old_c.ast_hash:
                    indirect_2hop_extra += 1
                    break

        prev_ver, prev_files, prev_hashes, prev_idx = curr_ver, curr_files, curr_hashes, curr_idx

    file_fp_count = max(0, file_level_flagged - ast_direct_flagged)
    file_fp_pct = round(file_fp_count / max(1, file_level_flagged) * 100.0, 2)
    noop_count = max(0, raw_symbol_flagged - ast_direct_flagged)
    noop_pct = round(noop_count / max(1, raw_symbol_flagged) * 100.0, 2)

    tot_0 = ast_direct_flagged
    tot_1 = ast_direct_flagged + indirect_1hop_flagged
    tot_2 = tot_1 + indirect_2hop_extra

    return {
        "package": pkg_name,
        "version_range": f"{snapshots[0][0]} -> {snapshots[-1][0]}",
        "versions_count": len(snapshots),
        "transitions": transitions,
        "total_symbol_checks": total_symbol_checks,
        "file_level_flagged": file_level_flagged,
        "file_level_over_invalidation_count": file_fp_count,
        "file_level_over_invalidation_pct": file_fp_pct,
        "raw_symbol_flagged": raw_symbol_flagged,
        "semantic_noop_filtered_count": noop_count,
        "semantic_noop_filtered_pct": noop_pct,
        "hop0_direct_flagged": tot_0,
        "hop1_indirect_extra": indirect_1hop_flagged,
        "hop1_total_flagged": tot_1,
        "hop2_indirect_extra": indirect_2hop_extra,
        "hop2_total_flagged": tot_2,
        "hop0_rate_pct": round(tot_0 / max(1, total_symbol_checks) * 100.0, 2),
        "hop1_rate_pct": round(tot_1 / max(1, total_symbol_checks) * 100.0, 2),
        "hop2_rate_pct": round(tot_2 / max(1, total_symbol_checks) * 100.0, 2),
        "file_rate_pct": round(file_level_flagged / max(1, total_symbol_checks) * 100.0, 2),
        "avg_pure_ast_ms": round(sum(pure_ast_times_ms) / max(1, len(pure_ast_times_ms)), 2),
        "changed_files_llm_tokens": changed_files_llm_tokens,
        "case_study_1hop_examples": case_examples,
    }


def main() -> None:
    results = []
    for cfg in PYPI_TARGETS:
        print(f"=== 加载并分析 SWE-Chain 包：{cfg['name']} ({cfg['oracle_dir']}) ===")
        snaps = load_pypi_version_snapshots(cfg)
        print(f"  成功加载 {len(snaps)} 个真实版本快照（{snaps[0][0]} -> {snaps[-1][0]}）")
        res = analyze_snapshots(cfg["name"], snaps)
        results.append(res)
        print(
            f"  [结果] 跃迁={res['transitions']}, 符号检查={res['total_symbol_checks']:,}, "
            f"文件级过度误杀={res['file_level_over_invalidation_pct']}%, "
            f"纯注释/排版去噪={res['semantic_noop_filtered_count']} ({res['semantic_noop_filtered_pct']}%), "
            f"0-hop={res['hop0_direct_flagged']}, +1-hop={res['hop1_indirect_extra']}, "
            f"+2-hop={res['hop2_indirect_extra']}, 纯AST耗时={res['avg_pure_ast_ms']} ms"
        )

    req_snaps = load_local_requests_snapshots()
    if len(req_snaps) >= 2:
        print(f"=== 分析本地 SWE-bench Lite 仓库：psf/requests ({req_snaps[0][0]} -> {req_snaps[-1][0]}) ===")
        res = analyze_snapshots("requests", req_snaps)
        results.append(res)
        print(
            f"  [结果] 跃迁={res['transitions']}, 符号检查={res['total_symbol_checks']:,}, "
            f"文件级过度误杀={res['file_level_over_invalidation_pct']}%, "
            f"纯注释/排版去噪={res['semantic_noop_filtered_count']} ({res['semantic_noop_filtered_pct']}%), "
            f"0-hop={res['hop0_direct_flagged']}, +1-hop={res['hop1_indirect_extra']}, "
            f"+2-hop={res['hop2_indirect_extra']}, 纯AST耗时={res['avg_pure_ast_ms']} ms"
        )

    tot_trans = sum(r["transitions"] for r in results)
    tot_checks = sum(r["total_symbol_checks"] for r in results)
    tot_file = sum(r["file_level_flagged"] for r in results)
    tot_file_fp = sum(r["file_level_over_invalidation_count"] for r in results)
    tot_raw = sum(r["raw_symbol_flagged"] for r in results)
    tot_noop = sum(r["semantic_noop_filtered_count"] for r in results)
    tot_h0 = sum(r["hop0_direct_flagged"] for r in results)
    tot_h1_ex = sum(r["hop1_indirect_extra"] for r in results)
    tot_h1 = sum(r["hop1_total_flagged"] for r in results)
    tot_h2_ex = sum(r["hop2_indirect_extra"] for r in results)
    tot_h2 = sum(r["hop2_total_flagged"] for r in results)
    avg_ast_ms = round(sum(r["avg_pure_ast_ms"] for r in results) / max(1, len(results)), 2)
    tot_tok = sum(r["changed_files_llm_tokens"] for r in results)

    overall_fp_pct = round(tot_file_fp / max(1, tot_file) * 100.0, 2)
    overall_noop_pct = round(tot_noop / max(1, tot_raw) * 100.0, 2)

    md_lines = [
        "# 真实开源代码库演进失效实证分析报告（5 大 Python 库 / 真实版本跃迁史）\n",
        f"> 覆盖 **5 个真实开源 Python 仓库**（SWE-Chain `flask`/`pyjwt`/`jinja2`/`attrs` + SWE-bench Lite `requests`）、"
        f"**{tot_trans} 次连续版本跃迁**、累计 **{tot_checks:,} 次符号级演进校验**（零 LLM API 费用，100% 真实源码）。\n",
        "## 一、文件级哈希过度误杀 vs. AST 归一化去噪（Contribution 1 核心证据）\n",
        "| 仓库 | 版本跨度 | 跃迁次数 | 符号检查总数 | 文件级触发数 | **文件级过度误杀率** | 符号原文变更 | **AST去噪(纯注释/排版)** | 纯 AST 增量耗时(ms) | 变动源码总 Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['package']}` | {r['version_range']} | {r['transitions']} | {r['total_symbol_checks']:,} | "
            f"{r['file_level_flagged']:,} | **{r['file_level_over_invalidation_pct']:.1f}%** | "
            f"{r['raw_symbol_flagged']:,} | {r['semantic_noop_filtered_count']} ({r['semantic_noop_filtered_pct']:.1f}%) | "
            f"{r['avg_pure_ast_ms']:.2f} | {r['changed_files_llm_tokens']:,} |"
        )
    md_lines.append(
        f"| **合计 / 均值** | **5 仓库** | **{tot_trans}** | **{tot_checks:,}** | "
        f"**{tot_file:,}** | **{overall_fp_pct:.1f}%** | "
        f"**{tot_raw:,}** | **{tot_noop} ({overall_noop_pct:.1f}%)** | "
        f"**{avg_ast_ms:.2f} ms** | **{tot_tok:,}** |"
    )

    md_lines += [
        "\n## 二、0-Hop vs. 1-Hop vs. 2-Hop 依赖传播帕累托对比（Contribution 2 核心证据）\n",
        "| 仓库 | 0-Hop 直接命中 | +1-Hop 依赖波及 | 1-Hop 总触发率 | +2-Hop 额外波及 | 2-Hop 总触发率 | 文件级哈希触发率 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['package']}` | {r['hop0_direct_flagged']} ({r['hop0_rate_pct']:.1f}%) | "
            f"+{r['hop1_indirect_extra']} | {r['hop1_rate_pct']:.1f}% | "
            f"+{r['hop2_indirect_extra']} | {r['hop2_rate_pct']:.1f}% | {r['file_rate_pct']:.1f}% |"
        )
    md_lines.append(
        f"| **总计** | **{tot_h0} ({tot_h0/max(1,tot_checks)*100:.1f}%)** | "
        f"**+{tot_h1_ex}** | **{tot_h1/max(1,tot_checks)*100:.1f}%** | "
        f"**+{tot_h2_ex}** | **{tot_h2/max(1,tot_checks)*100:.1f}%** | "
        f"**{tot_file/max(1,tot_checks)*100:.1f}%** |"
    )

    md_lines += ["\n## 三、自动捕获的真实跨文件 1-Hop 依赖变更案例（论文 Case Study 真实素材）\n"]
    for r in results:
        for ex in r["case_study_1hop_examples"]:
            callees = ", ".join(f"`{c}`" for c in ex["changed_1hop_callees"])
            md_lines.append(
                f"- **`{ex['package']}` ({ex['transition']})**：锚定符号 `{ex['anchored_symbol']}` 自身 AST 未改，"
                f"但其跨文件 1-hop 被调用依赖 {callees} 发生逻辑变更。"
            )

    out_dir = CODE_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "empirical_swechain_study.json"
    md_path = out_dir / "empirical_swechain_study.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n实证分析全部完成！报告已保存至：\n  - {md_path}\n  - {json_path}")


if __name__ == "__main__":
    main()
