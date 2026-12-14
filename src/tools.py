from functools import lru_cache
from pathlib import Path
import re
import unicodedata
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
}

LEAGUE_ALIASES = {
    "la liga": "La Liga",
    "laliga": "La Liga",
    "spanish la liga": "La Liga",
    "spain": "La Liga",
    "premier league": "Premier League",
    "epl": "Premier League",
    "liga inggris": "Premier League",
    "england": "Premier League",
    "serie a": "Serie A",
    "liga italia": "Serie A",
    "italy": "Serie A",
    "bundesliga": "Bundesliga",
    "liga jerman": "Bundesliga",
    "germany": "Bundesliga",
    "ligue 1": "Ligue 1",
    "liga prancis": "Ligue 1",
    "france": "Ligue 1",
}


TEAM_ALIASES = {
    "barca": "Barcelona",
    "fcb": "Barcelona",
    "real": "Real Madrid",
    "madrid": "Real Madrid",
    "los blancos": "Real Madrid",
    "atleti": "Atlético Madrid",
    "atletico": "Atlético Madrid",
    "atletico madrid": "Atlético Madrid",
    "betis": "Real Betis",
    "sociedad": "Real Sociedad",
    "la real": "Real Sociedad",
    "bilbao": "Athletic Club",
    "athletic bilbao": "Athletic Club",
    "depor": "Dep. A Coruña",
    "psg": "Paris Saint-Germain",
    "paris": "Paris Saint-Germain",
    "man city": "Manchester City",
    "city": "Manchester City",
    "mcfc": "Manchester City",
    "man utd": "Manchester United",
    "man united": "Manchester United",
    "mu": "Manchester United",
    "mufc": "Manchester United",
    "spurs": "Tottenham Hotspur",
    "tottenham": "Tottenham Hotspur",
    "gunners": "Arsenal",
    "wolves": "Wolverhampton Wanderers",
    "newcastle": "Newcastle United",
    "west ham": "West Ham United",
    "inter": "Internazionale",
    "inter milan": "Internazionale",
    "milan": "AC Milan",
    "juve": "Juventus",
    "roma": "AS Roma",
    "bayern": "Bayern Munich",
    "bvb": "Borussia Dortmund",
    "dortmund": "Borussia Dortmund",
    "leverkusen": "Bayer Leverkusen",
    "bayer": "Bayer Leverkusen",
    "leipzig": "RB Leipzig",
    "frankfurt": "Eintracht Frankfurt",
    "marseille": "Marseille",
    "om": "Marseille",
    "lyon": "Lyon",
    "ol": "Lyon",
    "monaco": "AS Monaco",
}


def _strip_accents(text: str) -> str:
    """Lowercase and strip diacritics/accents for accent-insensitive matching."""
    if not isinstance(text, str):
        text = str(text)
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower().strip()


def _resolve_team_alias(target: str) -> str:
    key = _strip_accents(target)
    return TEAM_ALIASES.get(key, target.strip())


def _series_contains_norm(series: pd.Series, query: str) -> pd.Series:
    """Accent- and case-insensitive substring match on a pandas Series."""
    q = _strip_accents(query)
    if not q:
        return pd.Series(True, index=series.index)
    return series.fillna("").astype(str).map(_strip_accents).str.contains(q, regex=False)


def _normalize_league(league: str | None) -> str | None:
    if not league:
        return None
    key = _strip_accents(league)
    if key in ("all", "semua", "top 5", "top5", "lintas liga"):
        return None
    return LEAGUE_ALIASES.get(key, league.strip())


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
    league: str | None = None,
) -> str:
    """Deterministic Pandas queries over Top 5 European leagues standings and player_stats CSVs."""
    qtype = query_type or "standings"
    chosen_metric = metric if metric in VALID_PLAYER_METRICS else "goals"
    norm_league = _normalize_league(league)

    if qtype == "standings":
        df = pd.read_csv(STATS_DIR / "standings.csv")
        if norm_league and "league" in df.columns:
            df = df[_series_contains_norm(df["league"], norm_league)]
        if target:
            resolved_team = _resolve_team_alias(target)
            filtered = df[_series_contains_norm(df["team"], resolved_team)]
            if filtered.empty and resolved_team != target:
                filtered = df[_series_contains_norm(df["team"], target)]
            if filtered.empty:
                scope = f" di {norm_league}" if norm_league else ""
                return f"Tim '{target}' tidak ditemukan di klasemen{scope}."
            label = f"{norm_league} - " if norm_league else "Top 5 Liga Eropa - "
            return f"**Klasemen {label}Filter: {target}**\n\n{_df_to_markdown(filtered)}"
        if norm_league:
            if df.empty:
                return f"Liga '{league}' tidak ditemukan di dataset klasemen."
            return f"**Klasemen {norm_league}**\n\n{_df_to_markdown(df)}"
        # Cross-league: show top_n overall by pts_per_mp
        if "league" in df.columns:
            top_df = df.sort_values(by=["pts_per_mp", "gd", "gf"], ascending=[False, False, False]).head(top_n)
            return f"**Perbandingan Klasemen Top {top_n} Tim Lintas Liga (Top 5 Eropa)**\n\n{_df_to_markdown(top_df)}"
        return f"**Klasemen Liga**\n\n{_df_to_markdown(df)}"

    df_players = pd.read_csv(STATS_DIR / "player_stats.csv")
    if norm_league and "league" in df_players.columns:
        df_players = df_players[_series_contains_norm(df_players["league"], norm_league)]

    # Pilih kolom display yang ringkas namun relevan dengan metrik
    display_cols = [
        "league",
        "player",
        "team",
        "pos",
        "mp",
        "goals",
        "assists",
        "goals_assists",
        "total_shots",
        "shots_on_target",
        "yellow_cards",
        "red_cards",
    ]
    if chosen_metric in ("saves", "shots_faced", "goals_conceded", "save_pct"):
        display_cols = [
            "league",
            "player",
            "team",
            "mp",
            "saves",
            "shots_faced",
            "goals_conceded",
            "save_pct",
        ]
    elif chosen_metric not in display_cols and chosen_metric in df_players.columns:
        display_cols.append(chosen_metric)

    display_cols = [c for c in display_cols if c in df_players.columns]
    tie_col = "mp" if "mp" in df_players.columns else chosen_metric
    scope_label = norm_league or "Top 5 Liga Eropa"

    # Hindari kiper dengan jumlah tembakan sangat kecil saat sort save_pct
    if chosen_metric == "save_pct" and "saves" in df_players.columns and "goals_conceded" in df_players.columns:
        gk_df = df_players[(df_players["pos"] == "GK") & ((df_players["saves"] + df_players["goals_conceded"]) >= 15)]
        if not gk_df.empty:
            df_players = gk_df
    # Hindari pemain dengan total_shots sangat kecil saat sort akurasi/konversi
    elif chosen_metric in ("shot_accuracy", "goal_conversion") and "total_shots" in df_players.columns:
        sh_df = df_players[df_players["total_shots"] >= 5]
        if not sh_df.empty:
            df_players = sh_df
    # Hindari sampel terlalu kecil untuk per_mp
    elif chosen_metric in ("goals_per_mp", "assists_per_mp", "goals_assists_per_mp") and "mp" in df_players.columns:
        mp_df = df_players[df_players["mp"] >= 3]
        if not mp_df.empty:
            df_players = mp_df

    if qtype == "player_detail" or (qtype == "league_leaderboard" and target):
        if not target:
            top_df = df_players.sort_values(by=[chosen_metric, tie_col], ascending=[False, False]).head(top_n)
            return f"**Statistik Pemain {scope_label} (Top {top_n} by `{chosen_metric}`)**\n\n{_df_to_markdown(top_df[display_cols])}"
        # Dukung jika Router menggabung beberapa nama di satu target (mis. "Haaland, Mbappe" atau "Haaland vs Mbappe")
        sub_targets = [t.strip() for t in re.split(r"\s*(?:,|&|\bvs\.?\b|\bdan\b|\band\b)\s*", target, flags=re.IGNORECASE) if t.strip()]
        if not sub_targets:
            sub_targets = [target]

        def _match_players(df_src: pd.DataFrame) -> pd.DataFrame:
            mask = pd.Series(False, index=df_src.index)
            for st_name in sub_targets:
                mask = mask | _series_contains_norm(df_src["player"], st_name)
            return df_src[mask]

        filtered = _match_players(df_players)
        # Fallback lintas liga jika LLM salah menebak liga pemain (misal mengira Mbappe masih di Ligue 1 atau Haaland di La Liga)
        if (filtered.empty or len(filtered) < len(sub_targets)) and norm_league and "league" in df_players.columns:
            all_players = pd.read_csv(STATS_DIR / "player_stats.csv")
            filtered_all = _match_players(all_players)
            if len(filtered_all) > len(filtered):
                filtered = filtered_all
        if filtered.empty:
            return f"Pemain '{target}' tidak ditemukan di dataset statistik {scope_label}."
        detail_cols = [c for c in [
            "league", "player", "team", "pos", "nation", "age", "mp", "starts", "sub_ins",
            "goals", "assists", "goals_assists", "goals_per_mp", "assists_per_mp",
            "total_shots", "shots_on_target", "shot_accuracy", "goal_conversion",
            "offsides", "fouls_committed", "fouls_suffered", "yellow_cards", "red_cards",
            "saves", "shots_faced", "goals_conceded", "save_pct",
        ] if c in filtered.columns]
        return f"**Detail Statistik Pemain ({target})**\n\n{_df_to_markdown(filtered[detail_cols])}"

    if qtype == "team_top_players":
        if target:
            resolved_team = _resolve_team_alias(target)
            filtered = df_players[_series_contains_norm(df_players["team"], resolved_team)]
            if filtered.empty and resolved_team != target:
                filtered = df_players[_series_contains_norm(df_players["team"], target)]
            if filtered.empty:
                return f"Tim '{target}' tidak ditemukan di dataset pemain {scope_label}."
        else:
            filtered = df_players
        top_df = filtered.sort_values(by=[chosen_metric, tie_col], ascending=[False, False]).head(top_n)
        label = target or scope_label
        return f"**Top {top_n} Pemain {label} berdasarkan `{chosen_metric}`**\n\n{_df_to_markdown(top_df[display_cols])}"

    # Default: league_leaderboard (mendukung 1 liga maupun lintas liga)
    top_df = df_players.sort_values(by=[chosen_metric, tie_col], ascending=[False, False]).head(top_n)
    return f"**Leaderboard {scope_label} Top {top_n} berdasarkan `{chosen_metric}`**\n\n{_df_to_markdown(top_df[display_cols])}"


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
