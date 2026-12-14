
from app.agents.agent_graph import agent_graph


async def run_coding_workflow(user_request: str) -> str:
    """
    Execute the Coding Agent through the LangGraph workflow.

    Args:
        user_request: The user's coding request.

    Returns:
        The Coding Agent's response.
    """

    result = await agent_graph.ainvoke({
        "user_request": user_request
    })

    return result["coding_result"]
