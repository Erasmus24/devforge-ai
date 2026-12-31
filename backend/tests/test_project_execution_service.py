
import asyncio

import pytest

from pathlib import Path

from app.services import test_execution_service as execution_service
from app.services.test_execution_service import (
    TestExecutionResult as ExecutionResult,
    execute_python_project_tests,
    execute_python_tests,
    validate_project_files,
)


def successful_result():
    return ExecutionResult(
        success=True,
        exit_code=0,
        output="2 passed",
        timed_out=False,
    )


def test_validate_project_files_accepts_nested_python_files():
    files = {
        "main.py": "from app.calculator import add",
        "app/calculator.py": "def add(a, b): return a + b",
    }

    result = validate_project_files(files)

    assert len(result) == 2
    assert "main.py" in result
    assert "app/calculator.py" in result


@pytest.mark.parametrize(
    "filename",
    [
        "../outside.py",
        "/outside.py",
        "folder/../../outside.py",
        "folder\\outside.py",
        "notes.txt",
        "test_generated.py",
    ],
)
def test_validate_project_files_rejects_unsafe_paths(filename):
    with pytest.raises(ValueError):
        validate_project_files({filename: "print('test')"})


def test_validate_project_files_rejects_empty_project():
    with pytest.raises(ValueError):
        validate_project_files({})


def test_validate_project_files_rejects_non_string_source():
    with pytest.raises(ValueError):
        validate_project_files({"main.py": 123})


def test_validate_project_files_rejects_oversized_file():
    oversized_source = "x" * 100_001

    with pytest.raises(ValueError):
        validate_project_files({"main.py": oversized_source})


def test_validate_project_files_rejects_case_insensitive_duplicates():
    files = {
        "Main.py": "print('first')",
        "main.py": "print('second')",
    }

    with pytest.raises(ValueError, match="case-insensitive"):
        validate_project_files(files)


def test_validate_project_files_rejects_case_insensitive_directory_collisions():
    files = {
        "Services/first.py": "print('first')",
        "services/second.py": "print('second')",
    }

    with pytest.raises(ValueError, match="case-insensitive"):
        validate_project_files(files)


def test_validate_project_files_rejects_too_many_files():
    files = {
        f"module_{index}.py": "x"
        for index in range(51)
    }

    with pytest.raises(ValueError, match="maximum of 50"):
        validate_project_files(files)


def test_validate_project_files_rejects_oversized_total_project():
    files = {
        f"module_{index}.py": "x" * 100_000
        for index in range(6)
    }

    with pytest.raises(ValueError, match="Total project size"):
        validate_project_files(files)


def test_execute_python_project_tests_writes_project_and_tests(
    monkeypatch,
):
    captured = {}

    def fake_docker_execution(workspace, timeout):
        captured["timeout"] = timeout
        captured["main"] = (
            workspace / "main.py"
        ).read_text(encoding="utf-8")
        captured["calculator"] = (
            workspace / "app" / "calculator.py"
        ).read_text(encoding="utf-8")
        captured["tests"] = (
            workspace / "test_generated.py"
        ).read_text(encoding="utf-8")

        captured["workspace"] = workspace

        return successful_result()

    monkeypatch.setattr(
        execution_service,
        "_run_docker_tests",
        fake_docker_execution,
    )

    result = asyncio.run(
        execute_python_project_tests(
            source_files={
                "main.py": "from app.calculator import add",
                "app/calculator.py": (
                    "def add(a, b):\n"
                    "    return a + b\n"
                ),
            },
            test_code=(
                "from app.calculator import add\n"
                "\n"
                "def test_add():\n"
                "    assert add(2, 3) == 5\n"
            ),
            timeout=45,
        )
    )

    assert result.success is True
    assert result.exit_code == 0
    assert result.output == "2 passed"

    assert captured["main"] == (
        "from app.calculator import add"
    )

    assert "def add" in captured["calculator"]
    assert "def test_add" in captured["tests"]
    assert captured["timeout"] == 45

    assert not Path(captured["workspace"]).exists()


def test_execute_python_project_tests_rejects_invalid_project():
    result = asyncio.run(
        execute_python_project_tests(
            source_files={"../outside.py": "print('unsafe')"},
            test_code="def test_example(): assert True",
        )
    )

    assert result.success is False
    assert result.exit_code is None
    assert "Project validation error" in result.output


def test_execute_python_project_tests_rejects_empty_tests():
    result = asyncio.run(
        execute_python_project_tests(
            source_files={"main.py": "print('hello')"},
            test_code="",
        )
    )

    assert result.success is False
    assert "Generated test code cannot be empty" in result.output


def test_existing_execute_python_tests_interface_is_preserved(
    monkeypatch,
):
    captured = {}

    def fake_docker_execution(workspace, timeout):
        captured["solution"] = (
            workspace / "solution.py"
        ).read_text(encoding="utf-8")
        captured["tests"] = (
            workspace / "test_solution.py"
        ).read_text(encoding="utf-8")

        return successful_result()

    monkeypatch.setattr(
        execution_service,
        "_run_docker_tests",
        fake_docker_execution,
    )

    result = asyncio.run(
        execute_python_tests(
            source_code="def add(a, b): return a + b",
            test_code="def test_add(): assert add(2, 3) == 5",
        )
    )

    assert result.success is True
    assert "def add" in captured["solution"]
    assert "def test_add" in captured["tests"]
