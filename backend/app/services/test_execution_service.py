
import asyncio
import logging
import shutil
import subprocess
import tempfile

from pathlib import Path, PurePosixPath

from pydantic import BaseModel


logger = logging.getLogger(__name__)

DOCKER_EXECUTABLE = (
    r"C:\Users\pc\AppData\Local\Programs\DockerDesktop"
    r"\resources\bin\docker.exe"
)

DOCKER_IMAGE = "devforge-test-runner:latest"

MAX_PROJECT_FILES = 50
MAX_FILE_SIZE = 100_000
MAX_PROJECT_SIZE = 500_000
MAX_TEST_CODE_SIZE = 200_000

GENERATED_TEST_FILENAME = "test_generated.py"


class TestExecutionResult(BaseModel):
    __test__ = False

    success: bool
    exit_code: int | None
    output: str
    timed_out: bool


def get_docker_executable() -> str:
    if Path(DOCKER_EXECUTABLE).is_file():
        return DOCKER_EXECUTABLE

    docker_from_path = shutil.which("docker")

    if docker_from_path:
        return docker_from_path

    raise FileNotFoundError(
        "Docker executable could not be located. "
        f"Checked: {DOCKER_EXECUTABLE}"
    )


def validate_project_files(
    source_files: dict[str, str],
) -> dict[str, str]:
    """
    Validate Python project files before writing them
    into the temporary Docker workspace.
    """

    if not isinstance(source_files, dict) or not source_files:
        raise ValueError("At least one Python source file is required.")

    if len(source_files) > MAX_PROJECT_FILES:
        raise ValueError(
            f"A maximum of {MAX_PROJECT_FILES} project files is allowed."
        )

    validated_files = {}
    seen_filenames = set()
    seen_directories = {}
    total_size = 0

    for filename, source_code in source_files.items():

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("Every project file must have a valid filename.")

        if not isinstance(source_code, str):
            raise ValueError(
                f"Source code for '{filename}' must be a string."
            )

        if "\\" in filename:
            raise ValueError(
                f"Invalid path separator in '{filename}'. "
                "Use forward slashes."
            )

        relative_path = PurePosixPath(filename)

        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or "." in relative_path.parts
            or ":" in filename
            or not relative_path.parts
        ):
            raise ValueError(
                f"Unsafe project file path: '{filename}'."
            )

        if relative_path.suffix.lower() != ".py":
            raise ValueError(
                f"Only Python files are supported: '{filename}'."
            )

        normalized_filename = relative_path.as_posix().casefold()

        if normalized_filename in seen_filenames:
            raise ValueError(
                f"Duplicate project filename (case-insensitive): '{filename}'."
            )

        seen_filenames.add(normalized_filename)

        directory_parts = []
        for part in relative_path.parts[:-1]:
            directory_parts.append(part)
            directory = "/".join(directory_parts)
            normalized_directory = directory.casefold()

            existing_directory = seen_directories.get(
                normalized_directory
            )

            if (
                existing_directory is not None
                and existing_directory != directory
            ):
                raise ValueError(
                    "Duplicate project directory "
                    f"(case-insensitive): '{directory}'."
                )

            seen_directories[normalized_directory] = directory

        if relative_path.name.lower() == GENERATED_TEST_FILENAME.lower():
            raise ValueError(
                f"'{GENERATED_TEST_FILENAME}' is reserved "
                "for generated tests."
            )

        file_size = len(source_code.encode("utf-8"))

        if file_size > MAX_FILE_SIZE:
            raise ValueError(
                f"Project file '{filename}' exceeds "
                f"the {MAX_FILE_SIZE}-byte limit."
            )

        total_size += file_size

        if total_size > MAX_PROJECT_SIZE:
            raise ValueError(
                f"Total project size exceeds "
                f"the {MAX_PROJECT_SIZE}-byte limit."
            )

        validated_files[filename] = source_code

    return validated_files


def _run_docker_tests(
    workspace: Path,
    timeout: int,
) -> TestExecutionResult:
    """
    Execute pytest inside the restricted Docker container.
    """

    docker_executable = get_docker_executable()

    command = [
        docker_executable,
        "run",
        "--rm",
        "--network",
        "none",
        "--memory=256m",
        "--cpus=1",
        "--pids-limit=64",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=16m",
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
        process = subprocess.run(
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

    except FileNotFoundError as error:
        logger.exception(
            "Docker executable or required file was not found."
        )

        return TestExecutionResult(
            success=False,
            exit_code=None,
            output=(
                f"Docker launch error: "
                f"{type(error).__name__}: {str(error)}"
            ),
            timed_out=False,
        )


async def execute_python_tests(
    source_code: str,
    test_code: str,
    timeout: int = 60,
) -> TestExecutionResult:
    """
    Execute a single Python solution and its pytest tests.

    This existing interface is preserved for LangGraph,
    the evaluation service and the existing API.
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

        return await asyncio.to_thread(
            _run_docker_tests,
            workspace,
            timeout,
        )

    except Exception as error:
        logger.exception("Docker test execution failed.")

        return TestExecutionResult(
            success=False,
            exit_code=None,
            output=(
                f"Execution error: "
                f"{type(error).__name__}: {repr(error)}"
            ),
            timed_out=False,
        )

    finally:
        shutil.rmtree(workspace, ignore_errors=True)


async def execute_python_project_tests(
    source_files: dict[str, str],
    test_code: str,
    timeout: int = 60,
) -> TestExecutionResult:
    """
    Execute generated pytest tests against a complete
    multi-file Python project inside Docker.

    Project files are mounted read-only. Generated tests
    are stored separately in the temporary workspace.
    """

    workspace = Path(
        tempfile.mkdtemp(prefix="devforge-project-test-")
    )

    try:
        validated_files = validate_project_files(source_files)

        if not isinstance(test_code, str) or not test_code.strip():
            raise ValueError("Generated test code cannot be empty.")

        if len(test_code.encode("utf-8")) > MAX_TEST_CODE_SIZE:
            raise ValueError(
                "Generated test code exceeds the allowed size limit."
            )

        for filename, source_code in validated_files.items():

            destination = workspace.joinpath(
                *PurePosixPath(filename).parts
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            destination.write_text(
                source_code,
                encoding="utf-8",
            )

        generated_tests = workspace / GENERATED_TEST_FILENAME

        generated_tests.write_text(
            test_code,
            encoding="utf-8",
        )

        logger.info(
            "Prepared Python project with %s source files.",
            len(validated_files),
        )

        return await asyncio.to_thread(
            _run_docker_tests,
            workspace,
            timeout,
        )

    except ValueError as error:
        return TestExecutionResult(
            success=False,
            exit_code=None,
            output=f"Project validation error: {str(error)}",
            timed_out=False,
        )

    except Exception as error:
        logger.exception(
            "Multi-file Python project test execution failed."
        )

        return TestExecutionResult(
            success=False,
            exit_code=None,
            output=(
                f"Project execution error: "
                f"{type(error).__name__}: {repr(error)}"
            ),
            timed_out=False,
        )

    finally:
        shutil.rmtree(workspace, ignore_errors=True)
