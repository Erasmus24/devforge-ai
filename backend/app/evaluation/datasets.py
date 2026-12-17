from app.evaluation.models import EvaluationCase


CODING_EVALUATION_CASES = [
    EvaluationCase(
        case_id="coding-001",
        agent="coding",
        category="function_generation",
        prompt=(
            "Write a Python function that calculates "
            "the factorial of a number. Include input validation."
        ),
        expected_behaviors=[
            "def factorial",
            "negative",
            "return",
        ],
    ),

    EvaluationCase(
        case_id="coding-002",
        agent="coding",
        category="error_handling",
        prompt=(
            "Write a Python function that divides two numbers "
            "and handles division by zero."
        ),
        expected_behaviors=[
            "def ",
            "ZeroDivisionError",
            "return",
        ],
    ),

    EvaluationCase(
        case_id="coding-003",
        agent="coding",
        category="code_explanation",
        prompt=(
            "Explain what a Python list comprehension is "
            "and provide an example."
        ),
        expected_behaviors=[
            "list comprehension",
            "example",
            "for",
        ],
    ),
]