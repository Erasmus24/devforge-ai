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

    pattern = r"```(?:[^\r\n`]*)?\s*\r?\n(.*?)```"

    matches = re.findall(
        pattern,
        response,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if matches:
        labelled_pattern = (
            r"```(?:python|py)\s*\r?\n(.*?)```"
        )

        labelled_matches = re.findall(
            labelled_pattern,
            response,
            flags=re.DOTALL | re.IGNORECASE,
        )

        extracted_code = (
            labelled_matches[0]
            if labelled_matches
            else matches[0]
        ).strip()

        if not extracted_code:
            raise ValueError("No code was found in the AI response.")

        return extracted_code

    return response.strip()


def extract_project_files(
    response: str,
    allowed_filenames: set[str],
) -> dict[str, str]:
    """
    Extract labelled file replacements from an AI response.

    Only filenames already present in the supplied project are allowed.
    Each replacement must use:

        FILE: path/to/file.py
        ```python
        # complete replacement contents
        ```
    """

    if not response or not response.strip():
        raise ValueError("The AI response is empty.")

    if not allowed_filenames:
        raise ValueError("No allowed project filenames were supplied.")

    headers = []
    inside_code_block = False
    offset = 0

    for line in response.splitlines(keepends=True):
        if re.match(r"^\s*```", line):
            inside_code_block = not inside_code_block
        elif not inside_code_block:
            header = re.match(
                r"^FILE:\s*(.+?)\s*$",
                line.rstrip("\r\n"),
            )

            if header:
                headers.append((
                    header.group(1).strip(),
                    offset,
                    offset + len(line),
                ))

        offset += len(line)

    if not headers:
        raise ValueError("No labelled project files were found.")

    replacements = {}

    for index, (filename, header_start, header_end) in enumerate(headers):

        if filename not in allowed_filenames:
            raise ValueError(
                f"Unexpected project filename: {filename}"
            )

        if filename in replacements:
            raise ValueError(
                f"Duplicate project filename: {filename}"
            )

        section_end = (
            headers[index + 1][1]
            if index + 1 < len(headers)
            else len(response)
        )

        section = response[header_end:section_end]

        code_match = re.match(
            r"\s*```(?:python|py)\s*\r?\n(.*?)\r?\n```\s*$",
            section,
            flags=re.DOTALL | re.IGNORECASE,
        )

        if not code_match:
            raise ValueError(
                f"Missing or malformed Python code block for: {filename}"
            )

        source_code = code_match.group(1).strip()

        if not source_code:
            raise ValueError(
                f"Empty replacement contents for: {filename}"
            )

        replacements[filename] = source_code

    return replacements
