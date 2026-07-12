from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

from hpfa.parsing import extract_code


@dataclass(frozen=True)
class CodeResult:
    passed: bool
    status: str
    log_tail: str


def run_pytest(
    model_text: str,
    tests: str,
    *,
    timeout: int = 30,
    allow_local_execution: bool = False,
) -> CodeResult:
    """Run benchmark tests in Docker by default; local execution is explicit."""
    code = extract_code(model_text)
    if not code:
        return CodeResult(False, "empty_code", "")
    if not tests.strip():
        return CodeResult(False, "missing_tests", "")
    with tempfile.TemporaryDirectory(prefix="hpfa-code-") as directory:
        solution_path = os.path.join(directory, "solution.py")
        test_path = os.path.join(directory, "test_solution.py")
        with open(solution_path, "w", encoding="utf-8") as handle:
            handle.write(code)
        with open(test_path, "w", encoding="utf-8") as handle:
            handle.write(tests)
        os.chmod(directory, 0o755)
        os.chmod(solution_path, 0o644)
        os.chmod(test_path, 0o644)

        if allow_local_execution:
            command = [sys.executable, "-m", "pytest", "-q", "--tb=line"]
            cwd = directory
            environment = {**os.environ, "PYTHONPATH": directory}
        else:
            if shutil.which("docker") is None:
                raise RuntimeError(
                    "Docker is required for safe code grading. Install Docker or pass "
                    "--allow-local-code-execution inside another isolation boundary."
                )
            command = [
                "docker", "run", "--rm",
                "--network", "none",
                "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--memory", "512m",
                "--cpus", "1",
                "--pids-limit", "64",
                "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges",
                "--user", "65534:65534",
                "-e", "PYTHONPATH=/work",
                "-e", "PYTHONDONTWRITEBYTECODE=1",
                "-v", f"{directory}:/work:ro",
                os.environ.get("HPFA_CODE_SANDBOX_IMAGE", "hpfa-code-sandbox:latest"),
                "python3", "-m", "pytest", "-q", "--tb=line",
                "-p", "no:cacheprovider", "/work/test_solution.py",
            ]
            cwd = None
            environment = os.environ.copy()
        try:
            process = subprocess.run(
                command,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=environment,
            )
        except subprocess.TimeoutExpired:
            return CodeResult(False, "timeout", "")
        log = ((process.stdout or "") + (process.stderr or ""))[-4000:]
        if not allow_local_execution and process.returncode == 125:
            raise RuntimeError(
                "Docker sandbox failed before pytest started. Check that Docker is running, "
                "the current user can access it, and hpfa-code-sandbox:latest exists.\n" + log
            )
        return CodeResult(process.returncode == 0, "pass" if process.returncode == 0 else "fail", log)


def test_source(row: dict) -> str:
    for key in ("test", "tests", "test_code", "pytest"):
        if row.get(key):
            return str(row[key])
    raise KeyError("Code row has no test/tests/test_code/pytest field")
