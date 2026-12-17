
from pydantic import BaseModel, Field


class EvaluationCase(BaseModel):
    """
    Represents one test case used to evaluate an AI agent.
    """

    case_id: str

    agent: str

    prompt: str

    expected_behaviors: list[str] = Field(
        min_length=1
    )

    category: str = "general"


class EvaluationResult(BaseModel):
    """
    Stores the outcome of evaluating an agent response.
    """

    case_id: str

    agent: str

    score: float = Field(
        ge=0,
        le=100
    )

    passed: bool

    matched_behaviors: list[str]

    missing_behaviors: list[str]

    generated_response: str

