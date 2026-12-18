
import pytest

from app.evaluation.code_evaluation_service import (
    extract_test_code,
)


def test_extract_test_code_from_complete_markdown_fence():
    response = """```python
def test_add():
    assert 2 + 3 == 5
```"""

    result = extract_test_code(response)

    assert result.startswith("def test_add")
    assert "```" not in result


def test_extract_test_code_from_incomplete_markdown_fence():
    response = """```python
def test_add():
    assert 2 + 3 == 5"""

    result = extract_test_code(response)

    assert result.startswith("def test_add")
    assert "```" not in result


def test_extract_test_code_rejects_missing_test_functions():
    response = """```python
def add(a, b):
    return a + b
```"""

    with pytest.raises(ValueError, match="pytest test functions"):
        extract_test_code(response)


def test_extract_test_code_rejects_empty_response():
    with pytest.raises(ValueError, match="empty response"):
        extract_test_code("")
