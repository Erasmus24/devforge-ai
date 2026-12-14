
from app.agents.graph_state import AgentState

from app.agents.coding_agent import run_coding_agent


async def coding_node(state: AgentState) -> dict:
    """
    LangGraph node responsible for coding tasks.

    Reads the user's request from shared state,
    executes the existing Coding Agent,
    and returns its result.
    """

    user_request = state["user_request"]

    result = await run_coding_agent(user_request)

    return {
        "coding_result": result,
        "current_agent": "coding",
    }
