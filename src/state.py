from typing import TypedDict


class DugoutState(TypedDict, total=False):
    question: str
    chat_history: list[dict]
    active_agents: list[str]
    rules_query: str | None
    stats_queries: list[dict]
    news_query: str | None
    routing_reasoning: str
    rules_result: str
    stats_result: str
    news_result: str
    final_answer: str
