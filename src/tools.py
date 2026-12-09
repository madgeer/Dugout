from functools import lru_cache
from pathlib import Path
import chromadb
import pandas as pd
from duckduckgo_search import DDGS
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "chroma_db"
STATS_DIR = BASE_DIR / "data" / "stats"
COLLECTION_NAME = "ifab_laws"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

VALID_PLAYER_METRICS = {
    "goals",
    "assists",
    "goals_assists",
    "non_penalty_goals",
    "pk_scored",
    "pk_attempted",
    "yellow_cards",
    "red_cards",
    "minutes",
    "nineties",
    "goals_per_90",
    "assists_per_90",
    "goals_assists_per_90",
    "mp",
    "starts",
    "age",
}


@lru_cache(maxsize=1)
def _get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _get_rules_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(name=COLLECTION_NAME)


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a Markdown table without external dependencies."""
    if df.empty:
        return "_Tidak ada data yang cocok._"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(val).replace("|", "\\|") for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def search_rules(query: str, top_k: int = 4) -> str:
    """Search IFAB Laws of the Game in ChromaDB using multilingual-e5-small."""
    try:
        model = _get_embedding_model()
        collection = _get_rules_collection()
    except Exception as exc:
        return f"[Rules Error] Gagal memuat ChromaDB/model: {exc}. Jalankan `python ingest.py` terlebih dahulu."

    query_embedding = model.encode(
        f"query: {query}",
        normalize_embeddings=True,
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    if not docs:
        return "Tidak ditemukan pasal aturan IFAB yang relevan."

    sections = []
    for doc, meta in zip(docs, metas):
        page = meta.get("page", "?")
        sections.append(f"**[IFAB Laws - Halaman {page}]**\n{doc.strip()}")
    return "\n\n---\n\n".join(sections)


def query_stats(
    query_type: str | None,
    target: str | None = None,
    metric: str | None = None,
    top_n: int = 10,
) -> str:
    """Deterministic Pandas queries over La Liga standings and player_stats CSVs."""
    qtype = query_type or "standings"
    chosen_metric = metric if metric in VALID_PLAYER_METRICS else "goals"

    if qtype == "standings":
        df = pd.read_csv(STATS_DIR / "standings.csv")
        if target:
            filtered = df[df["team"].str.contains(target, case=False, na=False)]
            if filtered.empty:
                return f"Tim '{target}' tidak ditemukan di klasemen La Liga."
            return f"**Klasemen La Liga (Filter: {target})**\n\n{_df_to_markdown(filtered)}"
        return f"**Klasemen La Liga**\n\n{_df_to_markdown(df)}"

    df_players = pd.read_csv(STATS_DIR / "player_stats.csv")
    display_cols = [
        "player",
        "team",
        "pos",
        "mp",
        "minutes",
        "goals",
        "assists",
        "goals_assists",
        "goals_per_90",
        "yellow_cards",
        "red_cards",
    ]
    if chosen_metric not in display_cols and chosen_metric in df_players.columns:
        display_cols.append(chosen_metric)

    if qtype == "player_detail":
        if not target:
            top_df = df_players.sort_values(by=chosen_metric, ascending=False).head(top_n)
            return f"**Statistik Pemain (Top {top_n} by {chosen_metric})**\n\n{_df_to_markdown(top_df[display_cols])}"
        filtered = df_players[df_players["player"].str.contains(target, case=False, na=False)]
        if filtered.empty:
            return f"Pemain '{target}' tidak ditemukan di dataset statistik La Liga."
        return f"**Detail Statistik Pemain ({target})**\n\n{_df_to_markdown(filtered[display_cols])}"

    if qtype == "team_top_players":
        if target:
            filtered = df_players[df_players["team"].str.contains(target, case=False, na=False)]
            if filtered.empty:
                return f"Tim '{target}' tidak ditemukan di dataset pemain La Liga."
        else:
            filtered = df_players
        top_df = filtered.sort_values(by=[chosen_metric, "minutes"], ascending=[False, False]).head(top_n)
        label = target or "Semua Tim"
        return f"**Top {top_n} Pemain {label} berdasarkan `{chosen_metric}`**\n\n{_df_to_markdown(top_df[display_cols])}"

    # Default: league_leaderboard
    top_df = df_players.sort_values(by=[chosen_metric, "minutes"], ascending=[False, False]).head(top_n)
    return f"**Leaderboard La Liga Top {top_n} berdasarkan `{chosen_metric}`**\n\n{_df_to_markdown(top_df[display_cols])}"


def search_news(query: str, max_results: int = 4) -> str:
    """Search latest football news via DuckDuckGo with safe error handling."""
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return "Tidak ditemukan berita terbaru untuk kueri tersebut."
        formatted = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "Tanpa judul")
            body = item.get("body", "")
            href = item.get("href", "")
            formatted.append(f"{idx}. **{title}**\n   {body}\n   Sumber: {href}")
        return "\n\n".join(formatted)
    except Exception as exc:
        return f"[News Warning] Pencarian berita DuckDuckGo sementara tidak tersedia ({exc})."
