
import asyncio
import tempfile
import shutil
import subprocess

from pathlib import Path
from pydantic import BaseModel


class TestExecutionResult(BaseModel):
    success: bool
    exit_code: int | None
    output: str
    timed_out: bool


async def execute_python_tests(
    source_code: str,
    test_code: str,
    timeout: int = 30,
) -> TestExecutionResult:
    """
    Execute Python source code and pytest tests
    inside an isolated Docker container.
    """

    workspace = Path(tempfile.mkdtemp(prefix="devforge-test-"))

    try:
        (workspace / "solution.py").write_text(
            source_code,
            encoding="utf-8",
        )

        (workspace / "test_solution.py").write_text(
            test_code,
            encoding="utf-8",
        )

        command = [
            "docker",
            "run",
            "--rm",
            "--network", "none",
            "--memory=256m",
            "--cpus=1",
            "--pids-limit=64",
            "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
            "--mount",
            f"type=bind,source={workspace.resolve()},target=/workspace,readonly",
            "devforge-test-runner:latest",
        ]

        try:
            process = await asyncio.to_thread(
                subprocess.run,
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )

            output = process.stdout + process.stderr

            return TestExecutionResult(
                success=process.returncode == 0,
                exit_code=process.returncode,
                output=output,
                timed_out=False,
            )

        except subprocess.TimeoutExpired as error:
            output = error.stdout or ""

            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")

            return TestExecutionResult(
                success=False,
                exit_code=None,
                output=(
                    f"Test execution exceeded {timeout} seconds.\n"
                    f"{output}"
                ),
                timed_out=True,
            )

    except Exception as error:
        return TestExecutionResult(
            success=False,
            exit_code=None,
            output=(
                f"Execution error: {type(error).__name__}: "
                f"{repr(error)}"
            ),
            timed_out=False,
        )

    finally:
        shutil.rmtree(workspace, ignore_errors=True)
