
import re


def extract_python_code(response: str) -> str:
    """
    Extract Python code from an AI response.

    Supports:
    - ```python ... ```
    - ```py ... ```
    - Generic fenced code blocks
    - Plain Python code when no fences exist
    """

    if not response or not response.strip():
        raise ValueError("The AI response is empty.")

    pattern = r"```(?:python|py)?\s*\n(.*?)```"

    matches = re.findall(
        pattern,
        response,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if matches:
        # Prefer a Python-labelled block.
        labelled_pattern = r"```(?:python|py)\s*\n(.*?)```"

        labelled_matches = re.findall(
            labelled_pattern,
            response,
            flags=re.DOTALL | re.IGNORECASE,
        )

        if labelled_matches:
            return labelled_matches[0].strip()

        return matches[0].strip()

    return response.strip()
