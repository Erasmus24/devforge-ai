from app.evaluation.datasets import CODING_EVALUATION_CASES
from app.evaluation.engine import evaluate_response
from app.evaluation.models import EvaluationResult
from app.agents.coding_agent import run_coding_agent


async def run_coding_evaluations() -> list[EvaluationResult]:
    """
    Run the Coding Agent against the evaluation dataset.
    """

    results = []

    for case in CODING_EVALUATION_CASES:

        response = await run_coding_agent(case.prompt)

        result = evaluate_response(
            case=case,
            response=response
        )

        results.append(result)

    return results