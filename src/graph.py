from langgraph.graph import END, START, StateGraph

from src.agents import pundit_node, router_node
from src.state import DugoutState
from src.tools import query_stats, search_news, search_rules


def rules_node(state: DugoutState) -> dict:
    query = state.get("rules_query") or state["question"]
    return {"rules_result": search_rules(query)}


def stats_node(state: DugoutState) -> dict:
    queries = state.get("stats_queries") or []
    if not queries:
        return {"stats_result": query_stats(query_type="standings")}
    parts = []
    for q in queries:
        parts.append(
            query_stats(
                query_type=q.get("query_type"),
                target=q.get("target"),
                metric=q.get("metric"),
                league=q.get("league"),
            )
        )
    return {"stats_result": "\n\n---\n\n".join(parts)}


def news_node(state: DugoutState) -> dict:
    query = state.get("news_query") or state["question"]
    return {"news_result": search_news(query)}


def route_to_agents(state: DugoutState) -> list[str]:
    agent_map = {
        "rules": "rules_node",
        "stats": "stats_node",
        "news": "news_node",
    }
    targets = [agent_map[a] for a in state.get("active_agents", []) if a in agent_map]
    return targets if targets else ["pundit_node"]


def build_graph():
    builder = StateGraph(DugoutState)
    builder.add_node("router", router_node)
    builder.add_node("rules_node", rules_node)
    builder.add_node("stats_node", stats_node)
    builder.add_node("news_node", news_node)
    builder.add_node("pundit_node", pundit_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_to_agents,
        ["rules_node", "stats_node", "news_node", "pundit_node"],
    )
    builder.add_edge("rules_node", "pundit_node")
    builder.add_edge("stats_node", "pundit_node")
    builder.add_edge("news_node", "pundit_node")
    builder.add_edge("pundit_node", END)

    return builder.compile()


dugout_app = build_graph()
