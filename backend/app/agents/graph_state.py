
from typing import TypedDict


class AgentState(TypedDict, total=False):
    """
    Shared state passed between DevForge AI agents.

    Each agent can read information from this state
    and contribute its own results.
    """

    # Original user request
    user_request: str

    # Individual agent results
    coding_result: str
    debugging_result: str
    testing_result: str
    code_review_result: str

    # Final consolidated response
    final_response: str

    # Workflow tracking
    current_agent: str
    errors: list[str]
