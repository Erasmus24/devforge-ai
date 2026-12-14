
from langgraph.graph import StateGraph, START, END

from app.agents.graph_state import AgentState
from app.agents.graph_nodes import coding_node

def build_agent_graph():
    """
    Build and compile the DevForge AI LangGraph workflow.
    """

    # Create the workflow using our shared state
    workflow = StateGraph(AgentState)

    # Register our Coding Agent node
    workflow.add_node("coding", coding_node)

    # Define the execution flow
    workflow.add_edge(START, "coding")
    workflow.add_edge("coding", END)

    # Compile the workflow
    return workflow.compile()

# Create the compiled graph
agent_graph = build_agent_graph()