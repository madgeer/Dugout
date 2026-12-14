"""Golden Evaluation Set for DugoutAI (Multi-Agent RAG).

Mengukur 3 metrik utama secara kuantitatif:
1. Retrieval Hit Rate (Rules Agent / ChromaDB) & Stats Accuracy (Pandas)
2. Routing Accuracy (Router Agent — Groq)
3. Groundedness / Faithfulness (Pundit Agent — Gemini)

Jalankan:
    python eval.py              # Evaluasi penuh (Offline + Live LLM)
    python eval.py --skip-llm   # Hanya evaluasi Retrieval & Stats (tanpa kuota API)
"""

import argparse
import re
import time
from dataclasses import dataclass, field

from src.agents import router_node
from src.graph import dugout_app, stats_node
from src.tools import query_stats, search_rules


@dataclass
class RulesEvalCase:
    name: str
    query: str
    expected_keywords: list[str]


@dataclass
class StatsEvalCase:
    name: str
    queries: list[dict]
    expected_substrings: list[str]


@dataclass
class E2EEvalCase:
    name: str
    question: str
    expected_agents: list[str]
    expected_min_stats_calls: int = 0
    expected_league: str | None = None
    chat_history: list[dict] = field(default_factory=list)
    must_ground_tokens: list[str] = field(default_factory=list)


RULES_CASES = [
    RulesEvalCase(
        name="Offside position",
        query="offside position offence interfering with play",
        expected_keywords=["offside", "opponent"],
    ),
    RulesEvalCase(
        name="Handball offence",
        query="handball offence deliberately touches ball hand arm",
        expected_keywords=["hand", "arm"],
    ),
    RulesEvalCase(
        name="DOGSO red card",
        query="denying obvious goal-scoring opportunity sending-off red card",
        expected_keywords=["goal-scoring", "sending-off"],
    ),
    RulesEvalCase(
        name="Penalty kick procedure",
        query="penalty kick ball on penalty mark goalkeeper goal line",
        expected_keywords=["penalty", "goalkeeper"],
    ),
    RulesEvalCase(
        name="VAR protocol",
        query="video assistant referee VAR clear and obvious error",
        expected_keywords=["var", "referee"],
    ),
]

STATS_CASES = [
    StatsEvalCase(
        name="Klasemen La Liga (Barcelona)",
        queries=[{"query_type": "standings", "league": "La Liga", "target": "Barcelona"}],
        expected_substrings=["Barcelona", "La Liga"],
    ),
    StatsEvalCase(
        name="Alias klub (barca & psg)",
        queries=[
            {"query_type": "standings", "target": "barca"},
            {"query_type": "standings", "target": "psg"},
        ],
        expected_substrings=["Barcelona", "Paris Saint-Germain"],
    ),
    StatsEvalCase(
        name="Normalisasi aksen (Mbappe)",
        queries=[{"query_type": "player_detail", "target": "Mbappe"}],
        expected_substrings=["Kylian Mbappé", "Real Madrid"],
    ),
    StatsEvalCase(
        name="Multi-call perbandingan (Haaland vs Mbappe)",
        queries=[
            {"query_type": "player_detail", "target": "Haaland"},
            {"query_type": "player_detail", "target": "Mbappe"},
        ],
        expected_substrings=["Erling Haaland", "Kylian Mbappé"],
    ),
    StatsEvalCase(
        name="Kiper save_pct lintas liga",
        queries=[{"query_type": "league_leaderboard", "metric": "save_pct"}],
        expected_substrings=["Ángel Fortuño", "85.7"],
    ),
]

E2E_CASES = [
    E2EEvalCase(
        name="Rules tunggal (Offside)",
        question="Apa aturan offside terbaru menurut IFAB Laws of the Game?",
        expected_agents=["rules"],
        must_ground_tokens=["Halaman"],
    ),
    E2EEvalCase(
        name="Stats tunggal (Klasemen Premier League)",
        question="Bagaimana klasemen Premier League saat ini?",
        expected_agents=["stats"],
        expected_min_stats_calls=1,
        expected_league="Premier League",
        must_ground_tokens=["Arsenal"],
    ),
    E2EEvalCase(
        name="Stats multi-call (Haaland vs Mbappe)",
        question="Bandingkan statistik Erling Haaland dan Kylian Mbappe musim ini.",
        expected_agents=["stats"],
        expected_min_stats_calls=2,
        must_ground_tokens=["Haaland", "Mbapp"],
    ),
    E2EEvalCase(
        name="Stats lintas liga (Kiper save_pct)",
        question="Siapa kiper dengan persentase penyelamatan (save_pct) tertinggi di Top 5 liga Eropa?",
        expected_agents=["stats"],
        expected_min_stats_calls=1,
        expected_league=None,
        must_ground_tokens=["Fortuño"],
    ),
    E2EEvalCase(
        name="Follow-up dengan chat_history",
        question="Kalau jumlah tembakan dan akurasi tembakannya gimana?",
        expected_agents=["stats"],
        expected_min_stats_calls=1,
        chat_history=[
            {"role": "user", "content": "Tampilkan statistik Raphinha musim ini."},
            {"role": "assistant", "content": "Raphinha (Barcelona) mencetak 21 gol dan 3 assist dalam 15 laga."},
        ],
        must_ground_tokens=["Raphinha"],
    ),
    E2EEvalCase(
        name="Gabungan paralel (Stats + Rules)",
        question="Siapa pemain dengan kartu kuning terbanyak di La Liga dan jelaskan aturan IFAB tentang kartu kuning dan merah.",
        expected_agents=["stats", "rules"],
        expected_min_stats_calls=1,
        expected_league="La Liga",
        must_ground_tokens=["Halaman"],
    ),
]


def eval_rules_retrieval() -> tuple[int, int]:
    print("\n=== 1. Evaluasi Rules Retrieval (ChromaDB + E5-small, top_k=4) ===")
    passed = 0
    for case in RULES_CASES:
        res = search_rules(case.query, top_k=4)
        low = res.lower()
        has_page = "halaman" in low
        hits = [kw for kw in case.expected_keywords if kw.lower() in low]
        ok = has_page and len(hits) == len(case.expected_keywords)
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {case.name} (keywords: {len(hits)}/{len(case.expected_keywords)}, citation: {has_page})")
    return passed, len(RULES_CASES)


def eval_stats_deterministic() -> tuple[int, int]:
    print("\n=== 2. Evaluasi Stats Tool (Pandas Deterministik + Multi-Call + Alias) ===")
    passed = 0
    for case in STATS_CASES:
        out = stats_node({"stats_queries": case.queries})["stats_result"]
        missing = [s for s in case.expected_substrings if s not in out]
        ok = len(missing) == 0
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        detail = "OK" if ok else f"missing: {missing}"
        print(f"  [{status}] {case.name} ({detail})")
    return passed, len(STATS_CASES)


def eval_e2e_llm() -> tuple[int, int, int, int]:
    print("\n=== 3. Evaluasi End-to-End (Router + LangGraph Paralel + Pundit Grounding) ===")
    route_ok = 0
    ground_ok = 0
    total = len(E2E_CASES)

    for case in E2E_CASES:
        t0 = time.perf_counter()
        state_in = {"question": case.question, "chat_history": case.chat_history}
        result = dugout_app.invoke(state_in)
        elapsed = time.perf_counter() - t0

        got_agents = set(result.get("active_agents", []))
        exp_agents = set(case.expected_agents)
        agents_match = got_agents == exp_agents

        stats_calls = result.get("stats_queries") or []
        calls_match = len(stats_calls) >= case.expected_min_stats_calls

        league_match = True
        if case.expected_league is not None and stats_calls:
            league_match = any(q.get("league") == case.expected_league for q in stats_calls)

        is_route_pass = agents_match and calls_match and league_match
        route_ok += int(is_route_pass)

        answer = result.get("final_answer", "")
        missing_tokens = [tok for tok in case.must_ground_tokens if tok.lower() not in answer.lower()]
        is_ground_pass = bool(answer.strip()) and len(missing_tokens) == 0
        ground_ok += int(is_ground_pass)

        print(
            f"  [{'PASS' if is_route_pass else 'FAIL'} Route | {'PASS' if is_ground_pass else 'FAIL'} Ground] "
            f"{case.name} ({elapsed:.1f}s) -> agents={sorted(got_agents)}, calls={len(stats_calls)}"
        )
        if not is_route_pass:
            print(f"     Expected agents={sorted(exp_agents)}, min_calls={case.expected_min_stats_calls}, league={case.expected_league}")
        if not is_ground_pass:
            print(f"     Missing grounded tokens in answer: {missing_tokens}")

    return route_ok, total, ground_ok, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden Evaluation Set untuk DugoutAI")
    parser.add_argument("--skip-llm", action="store_true", help="Lewati evaluasi Router & Pundit (offline only)")
    args = parser.parse_args()

    r_pass, r_tot = eval_rules_retrieval()
    s_pass, s_tot = eval_stats_deterministic()

    print("\n=== Ringkasan Offline ===")
    print(f"  Rules Retrieval Hit Rate : {r_pass}/{r_tot} ({r_pass / r_tot * 100:.1f}%)")
    print(f"  Stats Tool Accuracy      : {s_pass}/{s_tot} ({s_pass / s_tot * 100:.1f}%)")

    if not args.skip_llm:
        rt_pass, rt_tot, gr_pass, gr_tot = eval_e2e_llm()
        print("\n=== Ringkasan End-to-End (LLM) ===")
        print(f"  Routing Accuracy         : {rt_pass}/{rt_tot} ({rt_pass / rt_tot * 100:.1f}%)")
        print(f"  Answer Groundedness      : {gr_pass}/{gr_tot} ({gr_pass / gr_tot * 100:.1f}%)")


if __name__ == "__main__":
    main()
