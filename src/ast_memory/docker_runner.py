"""轻量级 Docker 沙箱运行器：适配个人笔记本（16G RAM / x86_64），安全执行真实仓库单元测试。"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DockerExecResult:
    """单次容器命令执行结果。"""

    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float


@dataclass
class TestRunResult:
    """容器内 pytest 单元测试执行结果。"""

    passed: bool
    passed_count: int
    failed_count: int
    returncode: int
    output: str
    elapsed_ms: float


_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+(?:failed|error)")


class DockerSandboxRunner:
    """面向轻量纯 Python 仓库的 Docker 隔离评测沙箱。"""

    def __init__(
        self,
        image: str = "python:3.10-slim",
        *,
        memory_limit: str = "2g",
        cpus: str = "2",
    ) -> None:
        self.image = image
        self.memory_limit = memory_limit
        self.cpus = cpus

    @staticmethod
    def check_engine() -> tuple[bool, str]:
        """检查本地 Docker 引擎是否可用。"""
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}} | {{.OSType}} | {{.Architecture}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return True, proc.stdout.strip()
        return False, (proc.stderr or proc.stdout).strip()

    def image_exists(self, image_name: str | None = None) -> bool:
        target = image_name or self.image
        proc = subprocess.run(
            ["docker", "image", "inspect", target],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0

    def ensure_image(self, image_name: str | None = None) -> str:
        """若本地不存在目标轻量镜像则自动拉取。"""
        target = image_name or self.image
        if not self.image_exists(target):
            subprocess.run(["docker", "pull", target], check=True)
        return target

    def build_cached_test_image(
        self,
        tag: str,
        pip_packages: list[str],
        *,
        base_image: str = "python:3.10-slim",
        work_dir: str | Path | None = None,
    ) -> str:
        """
        构建一个极轻量的本地复用测试镜像（例如预装 pytest + 仓库纯 Python 依赖），
        避免每次跑任务重复 pip install，体积仅 ~180-250 MB。
        """
        if self.image_exists(tag):
            return tag
        self.ensure_image(base_image)
        pkg_str = " ".join(pip_packages)
        dockerfile_lines = [
            f"FROM {base_image}",
            "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1",
            f"RUN pip install --no-cache-dir {pkg_str}",
            "WORKDIR /workspace",
        ]
        build_dir = Path(work_dir) if work_dir else Path(".docker_build_ctx")
        build_dir.mkdir(parents=True, exist_ok=True)
        df_path = build_dir / "Dockerfile"
        df_path.write_text("\n".join(dockerfile_lines) + "\n", encoding="utf-8")
        subprocess.run(
            ["docker", "build", "-t", tag, "-f", str(df_path), str(build_dir)],
            check=True,
        )
        return tag

    def run_shell(
        self,
        repo_path: str | Path,
        shell_cmd: str,
        *,
        image: str | None = None,
        timeout: int = 180,
        network: str = "none",
    ) -> DockerExecResult:
        """在一次性隔离容器（--rm）中挂载 repo_path 并执行 shell 命令。"""
        target_img = image or self.image
        abs_repo = str(Path(repo_path).resolve())
        cmd = [
            "docker",
            "run",
            "--rm",
            "--memory",
            self.memory_limit,
            "--cpus",
            self.cpus,
            "--network",
            network,
            "-v",
            f"{abs_repo}:/workspace",
            "-w",
            "/workspace",
            target_img,
            "sh",
            "-lc",
            shell_cmd,
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return DockerExecResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            elapsed_ms=elapsed_ms,
        )

    def run_pytest(
        self,
        repo_path: str | Path,
        test_targets: list[str],
        *,
        image: str | None = None,
        pythonpath: str = "/workspace",
        extra_args: str = "-q --tb=short",
        timeout: int = 180,
    ) -> TestRunResult:
        """在容器内运行指定 pytest 用例并解析通过/失败数量。"""
        quoted_targets = " ".join(f'"{t}"' for t in test_targets)
        shell_cmd = f'PYTHONPATH="{pythonpath}" pytest {extra_args} {quoted_targets}'
        res = self.run_shell(repo_path, shell_cmd, image=image, timeout=timeout, network="none")
        combined = (res.stdout + "\n" + res.stderr).strip()
        passed_m = _PASSED_RE.search(combined)
        failed_m = _FAILED_RE.search(combined)
        passed_cnt = int(passed_m.group(1)) if passed_m else 0
        failed_cnt = int(failed_m.group(1)) if failed_m else 0
        return TestRunResult(
            passed=(res.returncode == 0),
            passed_count=passed_cnt,
            failed_count=failed_cnt,
            returncode=res.returncode,
            output=combined,
            elapsed_ms=res.elapsed_ms,
        )


class LocalSandboxRunner(DockerSandboxRunner):
    """本地轻量调试沙箱（当 Docker Desktop 未启动时用于快速验证框架与本地 pytest 闭环）。"""

    def __init__(self, python_exe: str | None = None) -> None:
        super().__init__(image="local-python")
        import sys

        self.python_exe = python_exe or sys.executable

    def run_pytest(
        self,
        repo_path: str | Path,
        test_targets: list[str],
        *,
        image: str | None = None,
        pythonpath: str = "",
        extra_args: str = "-q --tb=short",
        timeout: int = 180,
    ) -> TestRunResult:
        import os

        abs_repo = str(Path(repo_path).resolve())
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{abs_repo}{os.pathsep}{existing_pp}" if existing_pp else abs_repo

        cmd = [self.python_exe, "-m", "pytest", *extra_args.split(), *test_targets]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=abs_repo,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        passed_m = _PASSED_RE.search(combined)
        failed_m = _FAILED_RE.search(combined)
        return TestRunResult(
            passed=(proc.returncode == 0),
            passed_count=int(passed_m.group(1)) if passed_m else 0,
            failed_count=int(failed_m.group(1)) if failed_m else 0,
            returncode=proc.returncode,
            output=combined,
            elapsed_ms=elapsed_ms,
        )
