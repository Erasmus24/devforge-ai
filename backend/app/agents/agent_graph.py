
from langgraph.graph import StateGraph, START, END

from app.agents.graph_state import AgentState

from app.agents.graph_nodes import (
    coding_node,
    debugging_node,
    testing_node,
    test_failure_debugging_node,
    code_review_node,
)


MAX_RETRIES = 2


def route_after_testing(state: AgentState) -> str:
    """
    Decide whether to proceed to code review
    or debug a failed test execution.
    """

    execution_result = state.get("test_execution_result", {})

    retry_count = state.get("retry_count", 0)

    # Tests passed: proceed to code review.
    if execution_result.get("success", False):
        return "code_review"

    # Maximum retries reached: stop retrying.
    if retry_count >= MAX_RETRIES:
        return "code_review"

    # Tests failed: attempt debugging.
    return "test_failure_debugging"


def route_after_failure_debugging(state: AgentState) -> str:
    """
    Retry testing only when failure debugging completed successfully.
    Stop the retry cycle when debugging itself fails.
    """

    execution = state.get("test_failure_debugging_execution", {})

    if execution.get("status") == "success":
        return "testing"

    return "code_review"


def build_agent_graph():
    """
    Build and compile the DevForge AI multi-agent workflow.

    Workflow:
    Coding -> Debugging -> Testing
                         |
                  Conditional routing
                    /         \
             Success          Failure
                |                |
           Code Review    Failure Debugging
                                 |
                              Testing
                         (Maximum 2 retries)
    """

    workflow = StateGraph(AgentState)

    # Register agent nodes.
    workflow.add_node("coding", coding_node)
    workflow.add_node("debugging", debugging_node)
    workflow.add_node("testing", testing_node)

    workflow.add_node(
        "test_failure_debugging",
        test_failure_debugging_node,
    )

    workflow.add_node("code_review", code_review_node)

    # Define the initial workflow.
    workflow.add_edge(START, "coding")
    workflow.add_edge("coding", "debugging")
    workflow.add_edge("debugging", "testing")

    # Route according to actual Docker test results.
    workflow.add_conditional_edges(
        "testing",
        route_after_testing,
        {
            "code_review": "code_review",
            "test_failure_debugging": "test_failure_debugging",
        },
    )

    # After debugging, retry testing only if failure debugging succeeded.
    workflow.add_conditional_edges(
        "test_failure_debugging",
        route_after_failure_debugging,
        {
            "testing": "testing",
            "code_review": "code_review",
        },
    )

    # Finish after code review.
    workflow.add_edge("code_review", END)

    return workflow.compile()


# Create compiled graph.
agent_graph = build_agent_graph()
