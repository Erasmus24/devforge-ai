
from app.evaluation.models import EvaluationCase


CODE_CORRECTNESS_CASES = [
    EvaluationCase(
        case_id="code-correctness-001",
        agent="coding",
        category="function_generation",
        prompt=(
            "Write a complete Python function named factorial "
            "that calculates the factorial of a non-negative "
            "integer. Include input validation. Reject negative "
            "numbers and non-integer inputs with appropriate "
            "exceptions. Include a short explanation."
        ),
        expected_behaviors=[
            "def factorial",
            "return",
        ],
    ),
    EvaluationCase(
        case_id="code-correctness-002",
        agent="coding",
        category="error_handling",
        prompt=(
            "Write a complete Python function named divide "
            "that divides two numbers. Handle division by zero "
            "appropriately and include input validation. "
            "Include a short explanation."
        ),
        expected_behaviors=[
            "def divide",
            "return",
            "ZeroDivisionError",
        ],
    ),
]
