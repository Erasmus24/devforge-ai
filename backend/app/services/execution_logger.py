
import json
import logging
import time

from datetime import datetime, timezone
from typing import Any


# Configure the DevForge execution logger.
logger = logging.getLogger("devforge.execution")

logger.setLevel(logging.INFO)

if not logger.handlers:

    handler = logging.StreamHandler()

    handler.setFormatter(
        logging.Formatter("%(message)s")
    )

    logger.addHandler(handler)


def start_execution(agent_name: str) -> dict[str, Any]:
    """
    Record the beginning of an agent execution.
    """

    execution_id = f"{agent_name}-{time.time_ns()}"

    execution_data = {
        "execution_id": execution_id,
        "agent": agent_name,
        "started_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "start_time": time.perf_counter(),
    }

    logger.info(
        json.dumps({
            "event": "agent_execution_started",
            "execution_id": execution_id,
            "agent": agent_name,
            "timestamp": execution_data["started_at"],
        })
    )

    return execution_data


def finish_execution(
    execution_data: dict[str, Any],
    success: bool,
    error: str | None = None,
) -> dict[str, Any]:
    """
    Record the completion of an agent execution.
    """

    completed_at = datetime.now(
        timezone.utc
    ).isoformat()

    duration = (
        time.perf_counter()
        - execution_data["start_time"]
    )

    result = {
        "execution_id": execution_data["execution_id"],
        "agent": execution_data["agent"],
        "started_at": execution_data["started_at"],
        "completed_at": completed_at,
        "duration_seconds": round(duration, 4),
        "status": "success" if success else "failure",
        "error": error,
    }

    logger.info(
        json.dumps({
            "event": "agent_execution_completed",
            **result,
        })
    )

    return result
