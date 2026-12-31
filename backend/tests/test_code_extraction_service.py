import pytest

from app.services.code_extraction_service import extract_python_code


def test_extracts_python_labelled_code_block():
    response = "```python\ndef solution():\n    return 42\n```"

    assert extract_python_code(response) == (
        "def solution():\n    return 42"
    )


def test_extracts_python_block_with_windows_line_endings():
    response = "```python\r\ndef solution():\r\n    return 42\r\n```"

    assert extract_python_code(response) == (
        "def solution():\r\n    return 42"
    )


def test_extracts_py_labelled_code_block():
    response = "```py\ndef solution():\n    return 42\n```"

    assert extract_python_code(response) == (
        "def solution():\n    return 42"
    )


def test_extracts_generic_fenced_code_block():
    response = "```text\ndef solution():\n    return 42\n```"

    assert extract_python_code(response) == (
        "def solution():\n    return 42"
    )


def test_prefers_python_block_over_generic_block():
    response = (
        "```text\nThis is explanatory text.\n```"
        "\n"
        "```python\ndef solution():\n    return 42\n```"
    )

    assert extract_python_code(response) == (
        "def solution():\n    return 42"
    )


def test_accepts_plain_python_code():
    response = "  def solution():\n      return 42  "

    assert extract_python_code(response) == (
        "def solution():\n      return 42"
    )


@pytest.mark.parametrize("response", ["", "   ", "\n\t"])
def test_rejects_empty_response(response):
    with pytest.raises(ValueError, match="AI response is empty"):
        extract_python_code(response)


def test_rejects_empty_python_code_block():
    response = "```python\n```"

    with pytest.raises(ValueError, match="No code was found"):
        extract_python_code(response)

from app.services.code_extraction_service import extract_project_files


def test_extracts_multiple_project_file_replacements():
    response = (
        "FILE: app.py\n"
        "```python\n"
        "def main():\n"
        "    return True\n"
        "```\n\n"
        "FILE: services/helper.py\n"
        "```python\n"
        "def helper():\n"
        "    return 42\n"
        "```"
    )

    result = extract_project_files(
        response,
        {"app.py", "services/helper.py"},
    )

    assert result == {
        "app.py": "def main():\n    return True",
        "services/helper.py": "def helper():\n    return 42",
    }


def test_extract_project_files_rejects_unexpected_filename():
    response = (
        "FILE: ../outside.py\n"
        "```python\n"
        "print('unsafe')\n"
        "```"
    )

    with pytest.raises(ValueError, match="Unexpected project filename"):
        extract_project_files(response, {"app.py"})


def test_extract_project_files_rejects_duplicate_filenames():
    response = (
        "FILE: app.py\n"
        "```python\n"
        "first = True\n"
        "```\n"
        "FILE: app.py\n"
        "```python\n"
        "second = True\n"
        "```"
    )

    with pytest.raises(ValueError, match="Duplicate project filename"):
        extract_project_files(response, {"app.py"})


def test_extract_project_files_rejects_missing_code_block():
    response = "FILE: app.py\nNo code block was provided."

    with pytest.raises(ValueError, match="Missing or malformed"):
        extract_project_files(response, {"app.py"})


def test_extract_project_files_rejects_empty_code_block():
    response = "FILE: app.py\n```python\n\n```"

    with pytest.raises(ValueError, match="Empty replacement contents"):
        extract_project_files(response, {"app.py"})



def test_extract_project_files_ignores_file_headers_inside_code():
    response = (
        "FILE: main.py\n"
        "```python\n"
        "def describe():\n"
        "    return \"\"\"Documentation:\n"
        "FILE: services/helper.py\n"
        "\"\"\"\n"
        "```\n"
    )

    result = extract_project_files(
        response,
        {"main.py", "services/helper.py"},
    )

    assert result == {
        "main.py": (
            "def describe():\n"
            "    return \"\"\"Documentation:\n"
            "FILE: services/helper.py\n"
            "\"\"\""
        )
    }
def test_extract_project_files_rejects_empty_allowed_filenames():
    response = "FILE: app.py\n```python\nvalue = 1\n```"

    with pytest.raises(ValueError, match="No allowed project filenames"):
        extract_project_files(response, set())