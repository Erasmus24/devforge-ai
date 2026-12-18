
import asyncio

from langgraph.graph import StateGraph, START, END

from app.agents.graph_state import AgentState

from app.agents.graph_nodes import (
    testing_node as run_testing_node,
    test_failure_debugging_node as run_test_failure_debugging_node,
)


def route_after_testing(state: AgentState) -> str:

    execution_result = state.get(
        "test_execution_result", {}
    )

    retry_count = state.get("retry_count", 0)

    if execution_result.get("success", False):
        return "end"

    if retry_count >= 2:
        return "end"

    return "debug"


def build_failure_test_graph():

    workflow = StateGraph(AgentState)

    workflow.add_node("testing", run_testing_node)
    workflow.add_node("debug", run_test_failure_debugging_node)

    workflow.add_edge(START, "testing")

    workflow.add_conditional_edges(
        "testing",
        route_after_testing,
        {
            "end": END,
            "debug": "debug",
        },
    )

    workflow.add_edge("debug", "testing")

    return workflow.compile()


async def main():

    failure_test_graph = build_failure_test_graph()

    broken_code = """
def divide(numerator, denominator):
    return numerator * denominator
"""

    result = await failure_test_graph.ainvoke({
        "user_request": (
            "Implement a divide function that divides two "
            "numbers and raises ValueError when the denominator "
            "is zero."
        ),

        "coding_result": f"```python\n{broken_code}\n```",

        "retry_count": 0,
        "test_execution_history": [],
    })

    print("\n--- EXECUTION HISTORY ---")

    history = result.get("test_execution_history", [])

    for attempt in history:

        print(f"\nAttempt: {attempt['attempt']}")
        print(f"Success: {attempt['success']}")
        print(f"Exit Code: {attempt['exit_code']}")
        print(f"Timed Out: {attempt['timed_out']}")
        print("Output:")
        print(attempt["output"])

    print("\n--- FAILURE ANALYSIS ---")
    print(
        result.get(
            "test_failure_analysis",
            "No failure analysis available."
        )
    )

    print("\n--- FINAL IMPLEMENTATION ---")
    print(result.get("source_code", "No source code returned."))

    print("\n--- FINAL SUMMARY ---")
    print("Total attempts:", len(history))
    print("Debugging retries:", result.get("retry_count", 0))
    print("Final result:", result.get("test_execution_result"))


if __name__ == "__main__":
    asyncio.run(main())
