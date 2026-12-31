
from app.agents.agent_graph import agent_graph
from app.services.execution_store import (
    initialize_database,
    save_workflow_execution,
)


def format_agent_metrics(
    agent_name: str,
    metrics: dict | None,
) -> str:
    """
    Format the latest execution metrics for an individual agent.
    """

    if not metrics:
        return f"""
### {agent_name}

- Status: Not executed or metrics unavailable
"""

    return f"""
### {agent_name}

- Execution ID: {metrics.get("execution_id", "N/A")}
- Agent Status: {metrics.get("status", "N/A")}
- Duration: {metrics.get("duration_seconds", "N/A")} seconds
- Started At: {metrics.get("started_at", "N/A")}
- Completed At: {metrics.get("completed_at", "N/A")}
- Error: {metrics.get("error") or "None"}
"""


def format_agent_execution_history(
    history: list[dict],
) -> str:
    """
    Format the complete chronological history of agent executions.
    """

    if not history:
        return "No agent executions were recorded."

    history_report = []

    for index, execution in enumerate(history, start=1):

        history_report.append(
            f"""
### Execution {index}: {execution.get("agent", "Unknown")}

- Execution ID: {execution.get("execution_id", "N/A")}
- Status: {execution.get("status", "N/A")}
- Duration: {execution.get("duration_seconds", "N/A")} seconds
- Started At: {execution.get("started_at", "N/A")}
- Completed At: {execution.get("completed_at", "N/A")}
- Error: {execution.get("error") or "None"}
"""
        )

    return "\n".join(history_report)


def format_test_execution_history(
    history: list[dict],
) -> str:
    """
    Format the complete history of Docker test executions.
    """

    if not history:
        return "No Docker execution attempts were recorded."

    history_report = []

    for attempt in history:

        history_report.append(
            f"""
### Attempt {attempt.get("attempt", "N/A")}

- Test Status: {"PASSED" if attempt.get("success") else "FAILED"}
- Exit Code: {attempt.get("exit_code")}
- Timed Out: {attempt.get("timed_out", False)}

**Execution Output:**

```text
{attempt.get("output", "")}
```
"""
        )

    return "\n".join(history_report)


async def run_coding_workflow(
    user_request: str,
    project_files: dict[str, str] | None = None,
) -> str:
    """
    Execute the DevForge AI multi-agent workflow
    and generate a consolidated execution report.
    """
    initialize_database()

    initial_state = {
        "user_request": user_request,
        "retry_count": 0,
        "test_execution_history": [],
        "agent_execution_history": [],
    }

    if project_files is not None:
        initial_state["project_files"] = project_files

    result = await agent_graph.ainvoke(initial_state)

    # Collect individual agent results.
    coding_result = result.get("coding_result", "")
    debugging_result = result.get("debugging_result", "")
    testing_result = result.get("testing_result", "")
    code_review_result = result.get("code_review_result", "")

    # Collect Docker test execution information.
    test_history = result.get(
        "test_execution_history", []
    )

    retry_count = result.get("retry_count", 0)

    final_execution_result = result.get(
        "test_execution_result", {}
    )

    # Collect complete agent execution history.
    agent_history = result.get(
        "agent_execution_history", []
    )

    # Persist the completed workflow and its execution history.
    final_test_status = (
        "not_run"
        if "test_execution_result" not in result
        else (
            "passed"
            if final_execution_result.get("success")
            else "failed"
        )
    )

    workflow_id = save_workflow_execution(
        user_request=user_request,
        agent_history=agent_history,
        test_history=test_history,
        retry_count=retry_count,
        final_test_status=final_test_status,
    )

    # Collect the latest execution metrics for each agent.
    agent_metrics = [
        (
            "Coding Agent",
            result.get("coding_execution"),
        ),
        (
            "Debugging Agent",
            result.get("debugging_execution"),
        ),
        (
            "Testing Agent",
            result.get("testing_execution"),
        ),
        (
            "Test Failure Debugging Agent",
            result.get("test_failure_debugging_execution"),
        ),
        (
            "Code Review Agent",
            result.get("code_review_execution"),
        ),
    ]

    agent_metrics_report = "\n".join(
        format_agent_metrics(name, metrics)
        for name, metrics in agent_metrics
    )

    # Build complete agent execution history.
    agent_history_report = format_agent_execution_history(
        agent_history
    )

    # Build Docker test execution history.
    test_history_report = format_test_execution_history(
        test_history
    )

    # Calculate observability summary metrics.
    total_agent_executions = len(agent_history)

    failed_agent_executions = sum(
        1
        for execution in agent_history
        if execution.get("status") == "failure"
    )

    successful_agent_executions = sum(
        1
        for execution in agent_history
        if execution.get("status") == "success"
    )

    total_agent_duration = sum(
        execution.get("duration_seconds", 0)
        for execution in agent_history
    )

    # Count how many times each agent executed.
    agent_attempt_counts = {}

    for execution in agent_history:
        agent_name = execution.get("agent", "unknown")

        agent_attempt_counts[agent_name] = (
            agent_attempt_counts.get(agent_name, 0) + 1
        )

    agent_attempt_report = (
        "\n".join(
            f"- {agent}: {count}"
            for agent, count in agent_attempt_counts.items()
        )
        if agent_attempt_counts
        else "No agent execution counts available."
    )

    # Collect workflow errors.
    errors = result.get("errors", [])

    errors_report = (
        "\n".join(f"- {error}" for error in errors)
        if errors
        else "No workflow errors recorded."
    )

    # Build consolidated execution report.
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

{test_history_report}

## 6. Execution Summary

- Total Docker attempts: {len(test_history)}
- Debugging retries: {retry_count}
- Final test status: {
    "NOT RUN"
    if final_test_status == "not_run"
    else ("PASSED" if final_test_status == "passed" else "FAILED")
}
- Final exit code: {final_execution_result.get("exit_code", "N/A")}
- Final execution timed out: {final_execution_result.get("timed_out", False)}

## 7. Code Review Agent

{code_review_result}

## 8. Latest Agent Execution Metrics

{agent_metrics_report}

## 9. Complete Agent Execution History

{agent_history_report}

## 10. Agent Observability Summary

- Total agent executions: {total_agent_executions}
- Successful executions: {successful_agent_executions}
- Failed executions: {failed_agent_executions}
- Total cumulative agent execution time: {round(total_agent_duration, 4)} seconds

### Agent Execution Counts

{agent_attempt_report}

## 11. Database Persistence

- Persistence Status: Successful
- Database: SQLite
- Workflow ID: {workflow_id}

## 12. Workflow Errors

{errors_report}
"""

    return final_response
