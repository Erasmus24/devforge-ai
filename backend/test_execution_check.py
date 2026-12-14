
import asyncio

from app.services.test_execution_service import execute_python_tests


async def main():
    source_code = """
def add(a, b):
    return a + b
"""

    test_code = """
from solution import add


def test_add():
    assert add(2, 3) == 5


def test_add_negative_numbers():
    assert add(-2, -3) == -5
"""

    result = await execute_python_tests(
        source_code=source_code,
        test_code=test_code,
    )

    print("\n--- DEVFORGE AI TEST EXECUTION ---")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
