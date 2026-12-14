
import asyncio

from app.agents.agent_graph import agent_graph


async def main():
    result = await agent_graph.ainvoke({
        "user_request": (
            "Write a Python function called divide that "
            "divides two numbers. It must raise a ValueError "
            "when the denominator is zero. "
            "The implementation must correctly handle "
            "negative numbers and floating-point values."
        ),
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
            "No failure analysis was required."
        )
    )

    print("\n--- FINAL SUMMARY ---")

    print("Total attempts:", len(history))
    print("Debugging retries:", result.get("retry_count", 0))

    print(
        "Final test result:",
        result.get("test_execution_result"),
    )


if __name__ == "__main__":
    asyncio.run(main())
