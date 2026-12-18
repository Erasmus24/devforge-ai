
import asyncio
import tempfile
import shutil
import subprocess
import logging

from pathlib import Path
from pydantic import BaseModel


logger = logging.getLogger(__name__)

DOCKER_EXECUTABLE = (
    r"C:\Users\pc\AppData\Local\Programs\DockerDesktop"
    r"\resources\bin\docker.exe"
)

DOCKER_IMAGE = "devforge-test-runner:latest"


class TestExecutionResult(BaseModel):
    success: bool
    exit_code: int | None
    output: str
    timed_out: bool


def get_docker_executable() -> str:
    """
    Resolve the Docker executable.

    Prefer the explicitly verified Docker Desktop path,
    then fall back to the executable available on PATH.
    """

    if Path(DOCKER_EXECUTABLE).is_file():
        return DOCKER_EXECUTABLE

    docker_from_path = shutil.which("docker")

    if docker_from_path:
        return docker_from_path

    raise FileNotFoundError(
        "Docker executable could not be located. "
        f"Checked: {DOCKER_EXECUTABLE}"
    )


async def execute_python_tests(
    source_code: str,
    test_code: str,
    timeout: int = 60,
) -> TestExecutionResult:
    """
    Execute Python source code and pytest tests
    inside an isolated Docker container.
    """

    workspace = Path(
        tempfile.mkdtemp(prefix="devforge-test-")
    )

    try:
        (workspace / "solution.py").write_text(
            source_code,
            encoding="utf-8",
        )

        (workspace / "test_solution.py").write_text(
            test_code,
            encoding="utf-8",
        )

        docker_executable = get_docker_executable()

        command = [
            docker_executable,
            "run",
            "--rm",
            "--network", "none",
            "--memory=256m",
            "--cpus=1",
            "--pids-limit=64",
            "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
            "--mount",
            (
                f"type=bind,source={workspace.resolve()},"
                "target=/workspace,readonly"
            ),
            DOCKER_IMAGE,
        ]

        logger.info(
            "Starting Docker test execution using: %s",
            docker_executable,
        )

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
                output = output.decode(
                    "utf-8",
                    errors="replace",
                )

            return TestExecutionResult(
                success=False,
                exit_code=None,
                output=(
                    f"Test execution exceeded {timeout} seconds.\n"
                    f"{output}"
                ),
                timed_out=True,
            )

        except FileNotFoundError as error:
            logger.exception(
                "Docker executable or required file was not found."
            )

            return TestExecutionResult(
                success=False,
                exit_code=None,
                output=(
                    "Docker launch error: "
                    f"{type(error).__name__}: {str(error)}"
                ),
                timed_out=False,
            )

    except Exception as error:
        logger.exception("Docker test execution failed.")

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
