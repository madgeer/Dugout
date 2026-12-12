from typing import TypedDict


class DugoutState(TypedDict, total=False):
    question: str
    active_agents: list[str]
    rules_query: str | None
    stats_query_type: str | None
    stats_league: str | None
    stats_target: str | None
    stats_metric: str | None
    news_query: str | None
    routing_reasoning: str
    rules_result: str
    stats_result: str
    news_result: str
    final_answer: str
