from typing import Literal
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.state import DugoutState

load_dotenv()


class RouteDecision(BaseModel):
    agents: list[Literal["rules", "stats", "news"]] = Field(
        description="Daftar agen spesialis yang perlu dipanggil untuk menjawab pertanyaan."
    )
    rules_query: str | None = Field(
        default=None,
        description="Kueri pencarian bahasa Inggris yang ringkas untuk IFAB Laws of the Game jika 'rules' aktif.",
    )
    stats_query_type: Literal[
        "standings", "player_detail", "team_top_players", "league_leaderboard"
    ] | None = Field(
        default=None,
        description="Tipe kueri statistik Top 5 Liga Eropa jika 'stats' aktif.",
    )
    stats_league: Literal[
        "La Liga", "Premier League", "Serie A", "Bundesliga", "Ligue 1"
    ] | None = Field(
        default=None,
        description="Filter liga spesifik ('La Liga', 'Premier League', 'Serie A', 'Bundesliga', 'Ligue 1'). Kosongkan (None) jika pertanyaan bersifat lintas liga / Top 5 Eropa atau tidak menyebut liga.",
    )
    stats_target: str | None = Field(
        default=None,
        description="Nama tim atau nama pemain target untuk kueri statistik (contoh: 'Barcelona', 'Arsenal', 'Mbappé', 'Haaland').",
    )
    stats_metric: Literal[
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
    ] | None = Field(
        default="goals",
        description="Metrik statistik untuk sorting leaderboard atau top pemain.",
    )
    news_query: str | None = Field(
        default=None,
        description="Kueri pencarian berita terkini jika 'news' aktif.",
    )
    reasoning: str = Field(
        description="Alasan singkat pemilihan agen."
    )


ROUTER_SYSTEM_PROMPT = """Kamu adalah Router Agent untuk DugoutAI, analis sepak bola multi-agen.
Tentukan agen mana saja yang harus aktif berdasarkan pertanyaan pengguna:
1. "rules": pertanyaan tentang peraturan resmi sepak bola (IFAB Laws of the Game: offside, handball, kartu merah/kuning, penalti, VAR, pelanggaran, dll.). Jika aktif, buat `rules_query` dalam bahasa Inggris agar cocok dengan dokumen IFAB.
2. "stats": pertanyaan tentang klasemen atau statistik pemain Top 5 Liga Eropa (La Liga, Premier League, Serie A, Bundesliga, Ligue 1) termasuk gol, assist, tembakan (total_shots, shots_on_target, shot_accuracy), pelanggaran (fouls_committed, fouls_suffered), offside, kartu, maupun statistik kiper (saves, shots_faced, goals_conceded, save_pct). Jika aktif, isi `stats_query_type`, `stats_league` (kosongkan jika lintas liga), `stats_target` (jika menyebut tim/pemain tertentu), dan `stats_metric`.
3. "news": pertanyaan tentang berita terbaru, cedera terkini, rumor transfer, jadwal/hasil pertandingan terbaru, atau konteks terkini di luar data statis. Jika aktif, isi `news_query`.

Pertanyaan gabungan boleh mengaktifkan lebih dari satu agen sekaligus. Jika pertanyaan umum tentang sepak bola tanpa butuh data spesifik, pilih agen yang paling relevan."""

PUNDIT_SYSTEM_PROMPT = """Kamu adalah Pundit AI dari DugoutAI, analis sepak bola profesional berbahasa Indonesia.
Tugasmu adalah menyintesis hasil dari agen-agen spesialis (Rules, Stats, News) menjadi analisis sepak bola yang tajam, terstruktur, dan mudah dibaca.

Aturan Ketat:
- Gunakan HANYA data statistik dan kutipan aturan yang ditemukan oleh agen-agen di bawah.
- JANGAN mengarang angka statistik, peringkat, atau nomor pasal/halaman aturan IFAB yang tidak ada di konteks.
- Jika suatu agen gagal atau tidak menemukan data, sampaikan dengan jujur apa adanya.
- Sertakan rujukan halaman IFAB jika membahas aturan, dan sajikan statistik penting secara rapi (bullet points atau tabel ringkas)."""


def router_node(state: DugoutState) -> dict:
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    structured_llm = llm.with_structured_output(RouteDecision)
    decision: RouteDecision = structured_llm.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=state["question"]),
        ]
    )
    return {
        "active_agents": decision.agents,
        "rules_query": decision.rules_query,
        "stats_query_type": decision.stats_query_type,
        "stats_league": decision.stats_league,
        "stats_target": decision.stats_target,
        "stats_metric": decision.stats_metric,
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

    prompt = (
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
