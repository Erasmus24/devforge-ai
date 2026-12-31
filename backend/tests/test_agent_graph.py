
import pytest

from app.agents.agent_graph import (
    MAX_RETRIES,
    route_after_testing,
    route_after_failure_debugging,
)


def test_successful_tests_route_to_code_review():
    state = {
        "test_execution_result": {
            "success": True,
        },
        "retry_count": 0,
    }

    result = route_after_testing(state)

    assert result == "code_review"


def test_failed_tests_route_to_failure_debugging():
    state = {
        "test_execution_result": {
            "success": False,
        },
        "retry_count": 0,
    }

    result = route_after_testing(state)

    assert result == "test_failure_debugging"


def test_failed_tests_stop_retrying_at_maximum_retries():
    state = {
        "test_execution_result": {
            "success": False,
        },
        "retry_count": MAX_RETRIES,
    }

    result = route_after_testing(state)

    assert result == "code_review"


def test_failed_tests_stop_retrying_after_maximum_retries():
    state = {
        "test_execution_result": {
            "success": False,
        },
        "retry_count": MAX_RETRIES + 1,
    }

    result = route_after_testing(state)

    assert result == "code_review"


def test_missing_execution_result_routes_to_failure_debugging():
    state = {
        "retry_count": 0,
    }

    result = route_after_testing(state)

    assert result == "test_failure_debugging"


def test_missing_retry_count_defaults_to_zero():
    state = {
        "test_execution_result": {
            "success": False,
        },
    }

    result = route_after_testing(state)

    assert result == "test_failure_debugging"


def test_successful_failure_debugging_routes_to_testing():
    state = {
        "test_failure_debugging_execution": {"status": "success"}
    }

    assert route_after_failure_debugging(state) == "testing"


def test_failed_failure_debugging_routes_to_code_review():
    state = {
        "test_failure_debugging_execution": {"status": "failure"}
    }

    assert route_after_failure_debugging(state) == "code_review"


def test_missing_failure_debugging_status_routes_to_code_review():
    state = {}

    assert route_after_failure_debugging(state) == "code_review"
