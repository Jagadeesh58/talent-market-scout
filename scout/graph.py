"""LangGraph StateGraph wiring for Talent Market Scout."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from scout import nodes
from scout.state import AgentState


def build_graph(checkpointer=None, store=None):
    """Build and compile the Talent Market Scout StateGraph."""
    g = StateGraph(AgentState)
    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("compute_stats", nodes.stats_node)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", nodes.route_after_intake, ["clarify", "plan_search", "compute_stats"])
    g.add_conditional_edges("clarify", nodes.route_after_intake, ["clarify", "plan_search", "compute_stats"])
    g.add_conditional_edges("plan_search", nodes.route_after_plan, ["approve_plan", "fetch_postings"])
    g.add_edge("approve_plan", "fetch_postings")
    g.add_conditional_edges("fetch_postings", nodes.route_after_fetch, ["broaden_search", "prepare_analysis"])
    g.add_edge("broaden_search", "fetch_postings")
    g.add_conditional_edges("prepare_analysis", nodes.fan_out, ["analyse_batch", "compute_stats"])
    g.add_edge("analyse_batch", "compute_stats")
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())
