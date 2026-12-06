from langgraph.graph import StateGraph, END
from state import AgentState
from fetch_node import fetch_node
from extract_node import extract_node

def build_graph():
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("fetch", fetch_node)
    workflow.add_node("extract", extract_node)

    # Linear flow
    workflow.set_entry_point("fetch")
    workflow.add_edge("fetch", "extract")
    workflow.add_edge("extract", END)

    return workflow.compile()

app = build_graph()