
from pydantic import BaseModel

from app.services.code_extraction_service import (
    extract_python_code,
)
from app.services.test_execution_service import (
    execute_python_tests,
)


class CodeCorrectnessResult(BaseModel):
    """
    Represents the result of executable code evaluation.
    """

    passed: bool

    exit_code: int | None

    output: str

    timed_out: bool

    extracted_code: str | None = None

    error: str | None = None


async def evaluate_python_code(
    response: str,
    test_code: str,
    timeout: int = 60,
) -> CodeCorrectnessResult:
    """
    Extract Python code from an AI response and
    evaluate it using the isolated Docker test runner.
    """

    try:
        source_code = extract_python_code(response)

        if not source_code.strip():
            raise ValueError(
                "No executable Python code was found."
            )

    except ValueError as error:
        return CodeCorrectnessResult(
            passed=False,
            exit_code=None,
            output="",
            timed_out=False,
            error=str(error),
        )

    execution_result = await execute_python_tests(
        source_code=source_code,
        test_code=test_code,
        timeout=timeout,
    )

    return CodeCorrectnessResult(
        passed=execution_result.success,
        exit_code=execution_result.exit_code,
        output=execution_result.output,
        timed_out=execution_result.timed_out,
        extracted_code=source_code,
    )
