from langgraph.graph import StateGraph, END
from state import AgentState
from fetch_node import fetch_node
from extract_node import extract_node
from compile_node import compile_node
from evaluate_node import evaluate_node

def should_continue(state: AgentState) -> str:
    if state.decision == "pass":
        return "end"
    if state.iteration >= state.max_iterations:
        return "end"          # force stop
    return "refine"           # loop back

def build_graph():
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("fetch", fetch_node)
    workflow.add_node("extract", extract_node)
    workflow.add_node("compile", compile_node)
    workflow.add_node("evaluate", evaluate_node)

    # Linear flow
    workflow.set_entry_point("fetch")
    workflow.add_edge("fetch", "extract")
    workflow.add_edge("extract", "compile")
    workflow.add_edge("compile", "evaluate")
    workflow.add_conditional_edges("evaluate", should_continue,
                                  {
                                      "end": END,
                                      "refine": "fetch"
                                  })
    
    return workflow.compile()

app = build_graph()

