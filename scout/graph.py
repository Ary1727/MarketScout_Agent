import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .jobs import AdzunaClient, make_search_tool
from .llm import LLM, build_llm
from .nodes import ScoutNodes
from .state import BatchInput, ScoutState


def build_graph(llm: LLM, search_tool, checkpointer=None, require_plan_approval: bool = False):
    n = ScoutNodes(llm, search_tool)
    g = StateGraph(ScoutState)
    g.add_node("intake", n.intake)
    g.add_node("clarify_check", n.clarify_check)
    g.add_node("ask_user", n.ask_user)
    g.add_node("plan_search", n.plan_search)
    g.add_node("fetch_postings", n.fetch_postings)
    g.add_node("broaden_search", n.broaden_search)
    g.add_node("plan_batches", n.plan_batches)
    g.add_node("analyse_batch", n.analyse_batch, input_schema=BatchInput)
    g.add_node("aggregate", n.aggregate)
    g.add_node("write_brief", n.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "clarify_check")
    g.add_conditional_edges(
        "clarify_check", n.route_clarify, {"ask_user": "ask_user", "plan_search": "plan_search"}
    )
    g.add_edge("ask_user", "clarify_check")

    if require_plan_approval:
        g.add_node("approve_plan", n.approve_plan)
        g.add_conditional_edges(
            "plan_search",
            n.route_after_plan_with_approval,
            {"approve_plan": "approve_plan", "plan_batches": "plan_batches"},
        )
        g.add_edge("approve_plan", "fetch_postings")
    else:
        g.add_conditional_edges(
            "plan_search",
            n.route_after_plan,
            {"fetch_postings": "fetch_postings", "plan_batches": "plan_batches"},
        )

    g.add_conditional_edges(
        "fetch_postings",
        n.route_enough,
        {"broaden_search": "broaden_search", "plan_batches": "plan_batches"},
    )
    g.add_edge("broaden_search", "fetch_postings")
    g.add_conditional_edges("plan_batches", n.fan_out, ["analyse_batch", "aggregate"])
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def make_graph(require_plan_approval: bool = False, checkpointer=None):
    llm = build_llm()
    llm.preflight()
    tool = make_search_tool(AdzunaClient.from_env())
    return build_graph(llm, tool, checkpointer, require_plan_approval)


def new_thread() -> dict:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}
