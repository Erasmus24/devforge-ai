from app.evaluation.models import EvaluationCase, EvaluationResult


def evaluate_response(
    case: EvaluationCase,
    response: str
) -> EvaluationResult:
    """
    Evaluate an agent response against required behavior markers.

    Each expected behavior is checked using a
    case-insensitive substring match.
    """

    normalized_response = response.lower()

    matched_behaviors = []
    missing_behaviors = []

    for behavior in case.expected_behaviors:

        if behavior.lower() in normalized_response:
            matched_behaviors.append(behavior)
        else:
            missing_behaviors.append(behavior)

    total_behaviors = len(case.expected_behaviors)

    score = (
        len(matched_behaviors) / total_behaviors
    ) * 100

    return EvaluationResult(
        case_id=case.case_id,
        agent=case.agent,
        score=round(score, 2),
        passed=score >= 80,
        matched_behaviors=matched_behaviors,
        missing_behaviors=missing_behaviors,
        generated_response=response
    )