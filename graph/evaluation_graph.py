from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from agents.web_agent import web_agent
from agents.code_agent import code_agent
from agents.doc_agent import doc_agent
from agents.vision_agent import vision_agent

class EvaluationState(TypedDict):
    web_results: List[Dict[str, Any]]
    code_results: List[Dict[str, Any]]
    doc_results: List[Dict[str, Any]]
    vision_results: List[Dict[str, Any]]

def build_graph():
    graph = StateGraph(EvaluationState)

    graph.add_node("web", web_agent)
    graph.add_node("code", code_agent)
    graph.add_node("doc", doc_agent)
    graph.add_node("vision", vision_agent)

    graph.set_entry_point("web")

    graph.add_edge("web", "code")
    graph.add_edge("web", "doc")
    graph.add_edge("web", "vision")

    graph.add_edge("code", END)
    graph.add_edge("doc", END)
    graph.add_edge("vision", END)

    return graph.compile()