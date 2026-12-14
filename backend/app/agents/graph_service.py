
from app.agents.agent_graph import agent_graph


async def run_coding_workflow(user_request: str) -> str:
    """
    Execute the DevForge AI multi-agent workflow
    and generate a consolidated execution report.
    """

    result = await agent_graph.ainvoke({
        "user_request": user_request,
        "retry_count": 0,
        "test_execution_history": [],
    })

    coding_result = result.get("coding_result", "")
    debugging_result = result.get("debugging_result", "")
    testing_result = result.get("testing_result", "")
    code_review_result = result.get("code_review_result", "")

    execution_history = result.get(
        "test_execution_history", []
    )

    retry_count = result.get("retry_count", 0)

    final_execution_result = result.get(
        "test_execution_result", {}
    )

    # Build execution history report.
    history_report = []

    for attempt in execution_history:
        history_report.append(
            f"""
### Attempt {attempt.get("attempt")}

- Success: {attempt.get("success")}
- Exit Code: {attempt.get("exit_code")}
- Timed Out: {attempt.get("timed_out")}

**Execution Output:**

```text
{attempt.get("output", "")}
```
"""
        )

    execution_history_report = (
        "\n".join(history_report)
        if history_report
        else "No Docker execution attempts were recorded."
    )

    final_response = f"""
# DevForge AI - Software Engineering Report

## 1. Coding Agent

{coding_result}

## 2. Initial Debugging Agent

{debugging_result}

## 3. Testing Agent

{testing_result}

## 4. Test Failure Analysis

{result.get("test_failure_analysis", "No test failure analysis was required.")}

## 5. Docker Test Execution History

{execution_history_report}

## 6. Execution Summary

- Total Docker attempts: {len(execution_history)}
- Debugging retries: {retry_count}
- Final test status: {final_execution_result.get("success", False)}
- Final exit code: {final_execution_result.get("exit_code")}
- Final execution timed out: {final_execution_result.get("timed_out", False)}

## 7. Code Review Agent

{code_review_result}
"""

    return final_response
