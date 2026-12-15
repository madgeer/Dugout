import json
import os
from typing import Literal
import urllib.request
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.state import DugoutState

load_dotenv()


StatsMetric = Literal[
    "goals",
    "assists",
    "goals_assists",
    "total_shots",
    "shots_on_target",
    "shot_accuracy",
    "goal_conversion",
    "offsides",
    "fouls_committed",
    "fouls_suffered",
    "yellow_cards",
    "red_cards",
    "own_goals",
    "goals_per_mp",
    "assists_per_mp",
    "goals_assists_per_mp",
    "saves",
    "shots_faced",
    "goals_conceded",
    "save_pct",
    "mp",
    "starts",
    "sub_ins",
    "age",
]


class StatsQuery(BaseModel):
    query_type: Literal[
        "standings", "player_detail", "team_top_players", "league_leaderboard"
    ] = Field(
        description="Tipe kueri statistik Top 5 Liga Eropa.",
    )
    league: Literal[
        "La Liga", "Premier League", "Serie A", "Bundesliga", "Ligue 1"
    ] | None = Field(
        default=None,
        description="Filter liga spesifik ('La Liga', 'Premier League', 'Serie A', 'Bundesliga', 'Ligue 1'). Kosongkan (None) jika lintas liga / Top 5 Eropa.",
    )
    target: str | None = Field(
        default=None,
        description="Nama tim atau pemain target (contoh: 'Barcelona', 'Arsenal', 'Mbappé', 'Haaland').",
    )
    metric: StatsMetric | None = Field(
        default="goals",
        description="Metrik statistik untuk sorting leaderboard atau top pemain.",
    )


class RouteDecision(BaseModel):
    agents: list[Literal["rules", "stats", "news"]] = Field(
        description="Daftar agen spesialis yang perlu dipanggil untuk menjawab pertanyaan."
    )
    rules_query: str | None = Field(
        default=None,
        description="Kueri pencarian bahasa Inggris yang ringkas untuk IFAB Laws of the Game jika 'rules' aktif.",
    )
    stats_queries: list[StatsQuery] = Field(
        default_factory=list,
        description="Daftar kueri statistik jika 'stats' aktif. Boleh lebih dari 1 untuk perbandingan (misal Haaland vs Mbappé, atau klasemen + top skor sekaligus).",
    )
    news_query: str | None = Field(
        default=None,
        description="Kueri pencarian berita terkini jika 'news' aktif.",
    )
    reasoning: str = Field(
        description="Alasan singkat pemilihan agen."
    )


ROUTER_SYSTEM_PROMPT = """Kamu adalah Router Agent untuk DugoutAI, analis sepak bola multi-agen.
Tentukan agen mana saja yang harus aktif berdasarkan pertanyaan pengguna (dan riwayat percakapan terakhir jika ada, untuk memahami pertanyaan follow-up seperti 'dia', 'mereka', 'kalau assist-nya?'):
1. "rules": pertanyaan tentang peraturan resmi sepak bola (IFAB Laws of the Game: offside, handball, kartu merah/kuning, penalti, VAR, pelanggaran, dll.). Jika aktif, buat `rules_query` dalam bahasa Inggris agar cocok dengan dokumen IFAB.
2. "stats": pertanyaan tentang klasemen atau statistik pemain Top 5 Liga Eropa (La Liga, Premier League, Serie A, Bundesliga, Ligue 1) termasuk gol, assist, tembakan (total_shots, shots_on_target, shot_accuracy, goal_conversion), pelanggaran (fouls_committed, fouls_suffered), offside, kartu, maupun statistik kiper (saves, shots_faced, goals_conceded, save_pct). Jika "stats" aktif, WAJIB isi `stats_queries` minimal 1 item. Satu objek `StatsQuery` hanya untuk 1 nama `target`; untuk membandingkan 2 pemain/tim, buat 2 objek `StatsQuery` terpisah. Untuk `player_detail`, kosongkan `league` (`null`) kecuali pengguna menyebut nama liga secara eksplisit.
3. "news": pertanyaan tentang berita terbaru, cedera terkini, rumor transfer, jadwal/hasil pertandingan terbaru, atau konteks terkini di luar data statis. Jika aktif, isi `news_query`.

Pertanyaan gabungan boleh mengaktifkan lebih dari satu agen sekaligus. Jika pertanyaan umum tentang sepak bola tanpa butuh data spesifik, pilih agen yang paling relevan."""

PUNDIT_SYSTEM_PROMPT = """Kamu adalah Pundit AI dari DugoutAI, analis sepak bola profesional berbahasa Indonesia.
Tugasmu adalah menyintesis hasil dari agen-agen spesialis (Rules, Stats, News) menjadi analisis sepak bola yang tajam, terstruktur, dan mudah dibaca.

Aturan Ketat:
- Gunakan HANYA data statistik dan kutipan aturan yang ditemukan oleh agen-agen di bawah.
- JANGAN mengarang angka statistik, peringkat, atau nomor pasal/halaman aturan IFAB yang tidak ada di konteks.
- Jika suatu agen gagal atau tidak menemukan data, sampaikan dengan jujur apa adanya.
- Sertakan rujukan halaman IFAB jika membahas aturan, dan sajikan statistik penting secara rapi (bullet points atau tabel ringkas)."""


def _format_history(history: list[dict] | None, max_turns: int = 6) -> str:
    if not history:
        return ""
    recent = history[-max_turns:]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "DugoutAI"
        content = str(msg.get("content", "")).strip()
        if len(content) > 400:
            content = content[:400] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


OLLAMA_JSON_GUIDE = """
Keluarkan HANYA JSON valid dengan struktur persis berikut:
{
  "agents": ["stats" | "rules" | "news"],
  "rules_query": string atau null,
  "stats_queries": [
    {"query_type": "standings" | "player_detail" | "team_top_players" | "league_leaderboard", "league": "La Liga" | "Premier League" | "Serie A" | "Bundesliga" | "Ligue 1" | null, "target": string atau null, "metric": "goals" | "assists" | "goals_assists" | "total_shots" | "shots_on_target" | "shot_accuracy" | "goal_conversion" | "offsides" | "fouls_committed" | "fouls_suffered" | "yellow_cards" | "red_cards" | "own_goals" | "goals_per_mp" | "assists_per_mp" | "goals_assists_per_mp" | "saves" | "shots_faced" | "goals_conceded" | "save_pct" | "mp" | "starts" | "sub_ins" | "age"}
  ],
  "news_query": string atau null,
  "reasoning": "alasan singkat"
}"""


def _route_with_ollama(user_prompt: str) -> RouteDecision:
    """Call local fine-tuned Qwen router via Ollama /api/chat with fast JSON mode."""
    model_name = os.getenv("OLLAMA_ROUTER_MODEL", "dugout-router")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    payload = json.dumps(
        {
            "model": model_name,
            "messages": [
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT + "\n" + OLLAMA_JSON_GUIDE},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "keep_alive": "15m",
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 256},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["message"]["content"]
    return RouteDecision.model_validate_json(content)


def router_node(state: DugoutState) -> dict:
    history_text = _format_history(state.get("chat_history"))
    user_prompt = state["question"]
    if history_text:
        user_prompt = (
            f"Riwayat Percakapan Terakhir:\n{history_text}\n\n"
            f"Pertanyaan Pengguna Saat Ini:\n{state['question']}"
        )

    provider = os.getenv("ROUTER_PROVIDER", "groq").strip().lower()
    if provider == "ollama":
        decision = _route_with_ollama(user_prompt)
    else:
        llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
        structured_llm = llm.with_structured_output(RouteDecision)
        decision = structured_llm.invoke(
            [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
    return {
        "active_agents": decision.agents,
        "rules_query": decision.rules_query,
        "stats_queries": [q.model_dump() for q in decision.stats_queries],
        "news_query": decision.news_query,
        "routing_reasoning": decision.reasoning,
        "rules_result": "",
        "stats_result": "",
        "news_result": "",
    }


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


def pundit_node(state: DugoutState) -> dict:
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.3)

    context_parts = []
    if state.get("rules_result"):
        context_parts.append(f"### Hasil Rules Agent (IFAB Laws)\n{state['rules_result']}")
    if state.get("stats_result"):
        context_parts.append(f"### Hasil Stats Agent (Top 5 Liga Eropa CSV)\n{state['stats_result']}")
    if state.get("news_result"):
        context_parts.append(f"### Hasil News Agent (DuckDuckGo)\n{state['news_result']}")

    context_text = "\n\n".join(context_parts) if context_parts else "Tidak ada data tambahan dari agen spesialis."
    history_text = _format_history(state.get("chat_history"))
    history_block = f"Riwayat Percakapan Terakhir:\n{history_text}\n\n" if history_text else ""

    prompt = (
        f"{history_block}"
        f"Pertanyaan Pengguna:\n{state['question']}\n\n"
        f"Data dari Agen Spesialis:\n{context_text}\n\n"
        "Berikan analisis lengkap dan tajam dalam bahasa Indonesia."
    )

    response = llm.invoke(
        [
            SystemMessage(content=PUNDIT_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )
    return {"final_answer": _extract_text(response.content)}
