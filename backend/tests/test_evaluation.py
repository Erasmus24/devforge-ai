import pytest

from app.evaluation.engine import evaluate_response
from app.evaluation.models import EvaluationCase


def create_test_case():
    return EvaluationCase(
        case_id="test-001",
        agent="coding",
        prompt="Write a factorial function.",
        expected_behaviors=[
            "def factorial",
            "negative",
            "return",
        ],
    )


def test_evaluation_passes_when_all_behaviors_match():

    case = create_test_case()

    response = """
    def factorial(number):
        if number < 0:
            raise ValueError("Negative numbers are not allowed.")
        return 1
    """

    result = evaluate_response(case, response)

    assert result.score == 100
    assert result.passed is True
    assert len(result.missing_behaviors) == 0


def test_evaluation_fails_when_behaviors_are_missing():

    case = create_test_case()

    response = """
    def factorial(number):
        return 1
    """

    result = evaluate_response(case, response)

    assert result.score == pytest.approx(66.67)
    assert result.passed is False
    assert "negative" in result.missing_behaviors


def test_evaluation_is_case_insensitive():

    case = create_test_case()

    response = """
    DEF FACTORIAL(number):
        NEGATIVE = True
        RETURN 1
    """

    result = evaluate_response(case, response)

    assert result.score == 100
    assert result.passed is True