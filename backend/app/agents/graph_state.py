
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

    # Extracted executable Python code
    source_code: str
    test_code: str

    # Actual Docker test execution results
    test_execution_result: dict

    # History of all Docker test execution attempts
    test_execution_history: list[dict]

    # Test failure analysis and correction tracking
    test_failure_analysis: str
    retry_count: int

    # Final consolidated response
    final_response: str

    # Workflow tracking
    current_agent: str
    errors: list[str]
