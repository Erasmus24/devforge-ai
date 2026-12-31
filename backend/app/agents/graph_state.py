
import operator

from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    """
    Shared state passed between DevForge AI agents.

    Each agent can read information from this state
    and contribute its own results.
    """

    # Original user request
    user_request: str

    # Optional multi-file Python project supplied to the workflow
    project_files: dict[str, str]
    project_changes: dict[str, str]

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

    # Individual agent execution metrics
    coding_execution: dict
    debugging_execution: dict
    testing_execution: dict
    test_failure_debugging_execution: dict
    code_review_execution: dict

    # Complete history of all agent executions.
    # LangGraph appends new records instead of replacing old ones.
    agent_execution_history: Annotated[
        list[dict],
        operator.add,
    ]

    # Final consolidated response
    final_response: str

    # Workflow tracking
    current_agent: str
    errors: list[str]
