"""Generate synthetic + curated training/validation JSONL for Router Agent fine-tuning.

Format output (ChatML messages):
    {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
Assistant output selalu JSON valid sesuai skema RouteDecision di src/agents.py.
"""

import json
import random
from pathlib import Path

from src.agents import ROUTER_SYSTEM_PROMPT

OUT_DIR = Path(__file__).resolve().parent


def _ex(user_text: str, decision: dict, history: str = "") -> dict:
    if history:
        user_prompt = (
            f"Riwayat Percakapan Terakhir:\n{history}\n\n"
            f"Pertanyaan Pengguna Saat Ini:\n{user_text}"
        )
    else:
        user_prompt = user_text

    return {
        "messages": [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)},
        ]
    }


def build_examples() -> list[dict]:
    examples: list[dict] = []

    # 1. Rules-only (IFAB)
    rules_pairs = [
        ("Apa aturan offside terbaru menurut IFAB?", "offside position offence interfering with play", "Pertanyaan mengenai aturan resmi offside IFAB."),
        ("Kapan pemain dianggap handball di kotak penalti?", "handball offence deliberately touches ball hand arm penalty", "Pertanyaan aturan handball IFAB."),
        ("Apa syarat kartu merah langsung untuk DOGSO?", "denying obvious goal-scoring opportunity DOGSO sending-off red card", "Pertanyaan aturan kartu merah DOGSO IFAB."),
        ("Bolehkah kiper maju sebelum penalti ditendang?", "penalty kick goalkeeper movement goal line before kick", "Pertanyaan prosedur tendangan penalti IFAB."),
        ("Kapan VAR boleh membatalkan gol?", "VAR protocol review goal clear and obvious error", "Pertanyaan protokol VAR IFAB."),
        ("Berapa lama kiper boleh pegang bola?", "goalkeeper holding ball time limit offence", "Pertanyaan aturan batas waktu kiper memegang bola."),
        ("Kalau bola kena wasit gimana aturannya?", "ball touches referee dropped ball restart", "Pertanyaan aturan bola menyentuh wasit IFAB."),
        ("Apa beda indirect free kick dan direct free kick?", "direct free kick vs indirect free kick offences", "Pertanyaan perbedaan tendangan bebas IFAB."),
    ]
    for q, rq, reason in rules_pairs:
        examples.append(_ex(q, {
            "agents": ["rules"],
            "rules_query": rq,
            "stats_queries": [],
            "news_query": None,
            "reasoning": reason,
        }))

    # 2. Standings per liga & tim (termasuk alias)
    standings_pairs = [
        ("Bagaimana klasemen La Liga sekarang?", "La Liga", None, "Meminta klasemen La Liga."),
        ("Klasemen Premier League saat ini gimana?", "Premier League", None, "Meminta klasemen Premier League."),
        ("Lihat klasemen Serie A dong", "Serie A", None, "Meminta klasemen Serie A."),
        ("Posisi tim di Bundesliga sekarang", "Bundesliga", None, "Meminta klasemen Bundesliga."),
        ("Klasemen Ligue 1 terbaru", "Ligue 1", None, "Meminta klasemen Ligue 1."),
        ("Posisi barca di klasemen sekarang?", "La Liga", "Barcelona", "Filter klasemen Barcelona di La Liga."),
        ("Peringkat psg di liga prancis", "Ligue 1", "Paris Saint-Germain", "Filter klasemen PSG di Ligue 1."),
        ("Man City peringkat berapa di EPL?", "Premier League", "Manchester City", "Filter klasemen Manchester City di Premier League."),
        ("Posisi Inter di Serie A", "Serie A", "Internazionale", "Filter klasemen Inter di Serie A."),
        ("Tim dengan poin per pertandingan tertinggi di Top 5 Eropa", None, None, "Perbandingan klasemen lintas Top 5 Liga Eropa."),
    ]
    for q, league, target, reason in standings_pairs:
        examples.append(_ex(q, {
            "agents": ["stats"],
            "rules_query": None,
            "stats_queries": [{"query_type": "standings", "league": league, "target": target, "metric": "goals"}],
            "news_query": None,
            "reasoning": reason,
        }))

    # 3. Leaderboard metrik mendalam (single & lintas liga)
    leaderboard_pairs = [
        ("Siapa top skor La Liga?", "La Liga", "goals", "Top skor La Liga."),
        ("Top assist Premier League siapa aja?", "Premier League", "assists", "Top assist Premier League."),
        ("Pemain dengan kontribusi gol dan assist tertinggi di Top 5 Eropa", None, "goals_assists", "Leaderboard G+A lintas liga."),
        ("Siapa yang paling sering nembak di Bundesliga?", "Bundesliga", "total_shots", "Leaderboard total tembakan Bundesliga."),
        ("Pemain dengan shots on target terbanyak di Serie A", "Serie A", "shots_on_target", "Leaderboard shots on target Serie A."),
        ("Akurasi tembakan terbaik di Top 5 liga Eropa", None, "shot_accuracy", "Leaderboard shot_accuracy lintas liga."),
        ("Siapa pemain dengan konversi gol terbaik di La Liga?", "La Liga", "goal_conversion", "Leaderboard goal_conversion La Liga."),
        ("Pemain paling sering offside di Top 5 Eropa", None, "offsides", "Leaderboard offsides lintas liga."),
        ("Siapa yang paling banyak melakukan pelanggaran di Ligue 1?", "Ligue 1", "fouls_committed", "Leaderboard fouls_committed Ligue 1."),
        ("Pemain dengan kartu kuning terbanyak di Premier League", "Premier League", "yellow_cards", "Leaderboard kartu kuning Premier League."),
        ("Siapa kiper dengan penyelamatan terbanyak di Serie A?", "Serie A", "saves", "Leaderboard saves kiper Serie A."),
        ("Kiper dengan save percentage tertinggi di Top 5 liga Eropa", None, "save_pct", "Leaderboard save_pct kiper lintas liga."),
    ]
    for q, league, metric, reason in leaderboard_pairs:
        examples.append(_ex(q, {
            "agents": ["stats"],
            "rules_query": None,
            "stats_queries": [{"query_type": "league_leaderboard", "league": league, "target": None, "metric": metric}],
            "news_query": None,
            "reasoning": reason,
        }))

    # 4. Player detail & Team top players
    detail_pairs = [
        ("Tampilkan statistik lengkap Raphinha musim ini", "player_detail", "La Liga", "Raphinha", "goals"),
        ("Statistik Mbappe di Real Madrid", "player_detail", "La Liga", "Mbappe", "goals"),
        ("Cek performa Erling Haaland musim ini", "player_detail", "Premier League", "Haaland", "goals"),
        ("Siapa top skor Arsenal musim ini?", "team_top_players", "Premier League", "Arsenal", "goals"),
        ("Pemain Real Madrid dengan kartu kuning terbanyak", "team_top_players", "La Liga", "Real Madrid", "yellow_cards"),
        ("Top assist Barcelona siapa?", "team_top_players", "La Liga", "Barcelona", "assists"),
    ]
    for q, qtype, league, target, metric in detail_pairs:
        examples.append(_ex(q, {
            "agents": ["stats"],
            "rules_query": None,
            "stats_queries": [{"query_type": qtype, "league": league, "target": target, "metric": metric}],
            "news_query": None,
            "reasoning": f"Kueri {qtype} untuk {target}.",
        }))

    # 5. Multi-call Stats (perbandingan / gabungan stats)
    examples.append(_ex(
        "Bandingkan statistik Haaland dan Kylian Mbappe musim ini",
        {
            "agents": ["stats"],
            "rules_query": None,
            "stats_queries": [
                {"query_type": "player_detail", "league": "Premier League", "target": "Haaland", "metric": "goals"},
                {"query_type": "player_detail", "league": "La Liga", "target": "Mbappe", "metric": "goals"},
            ],
            "news_query": None,
            "reasoning": "Membandingkan dua pemain menggunakan dua kueri player_detail.",
        },
    ))
    examples.append(_ex(
        "Siapa top skor La Liga dan bagaimana posisi Barcelona di klasemen?",
        {
            "agents": ["stats"],
            "rules_query": None,
            "stats_queries": [
                {"query_type": "league_leaderboard", "league": "La Liga", "target": None, "metric": "goals"},
                {"query_type": "standings", "league": "La Liga", "target": "Barcelona", "metric": "goals"},
            ],
            "news_query": None,
            "reasoning": "Membutuhkan leaderboard top skor sekaligus posisi Barcelona di klasemen La Liga.",
        },
    ))
    examples.append(_ex(
        "Bandingkan klasemen Barca dan PSG di liganya masing-masing",
        {
            "agents": ["stats"],
            "rules_query": None,
            "stats_queries": [
                {"query_type": "standings", "league": "La Liga", "target": "Barcelona", "metric": "goals"},
                {"query_type": "standings", "league": "Ligue 1", "target": "Paris Saint-Germain", "metric": "goals"},
            ],
            "news_query": None,
            "reasoning": "Membandingkan klasemen Barcelona dan PSG di dua liga berbeda.",
        },
    ))

    # 6. Follow-up dengan chat_history
    examples.append(_ex(
        "Kalau jumlah tembakan dan akurasinya gimana?",
        {
            "agents": ["stats"],
            "rules_query": None,
            "stats_queries": [
                {"query_type": "player_detail", "league": "La Liga", "target": "Raphinha", "metric": "shot_accuracy"}
            ],
            "news_query": None,
            "reasoning": "Follow-up merujuk ke Raphinha dari riwayat percakapan terakhir.",
        },
        history="User: Tampilkan statistik Raphinha musim ini.\nDugoutAI: Raphinha (Barcelona) mencetak 21 gol dan 3 assist dalam 15 laga.",
    ))
    examples.append(_ex(
        "Kalau assist-nya dibanding Lamine Yamal?",
        {
            "agents": ["stats"],
            "rules_query": None,
            "stats_queries": [
                {"query_type": "player_detail", "league": "La Liga", "target": "Raphinha", "metric": "assists"},
                {"query_type": "player_detail", "league": "La Liga", "target": "Lamine Yamal", "metric": "assists"},
            ],
            "news_query": None,
            "reasoning": "Follow-up membandingkan assist Raphinha dari riwayat dengan Lamine Yamal.",
        },
        history="User: Tampilkan statistik Raphinha musim ini.\nDugoutAI: Raphinha (Barcelona) mencetak 21 gol dan 3 assist dalam 15 laga.",
    ))

    # 7. News & Multi-Agent Paralel
    examples.append(_ex(
        "Bagaimana kabar cedera pemain Real Madrid minggu ini?",
        {
            "agents": ["news"],
            "rules_query": None,
            "stats_queries": [],
            "news_query": "Real Madrid injury news latest",
            "reasoning": "Pertanyaan berita cedera terkini membutuhkan News Agent.",
        },
    ))
    examples.append(_ex(
        "Ada rumor transfer Premier League terbaru pekan ini?",
        {
            "agents": ["news"],
            "rules_query": None,
            "stats_queries": [],
            "news_query": "Premier League transfer rumors latest news",
            "reasoning": "Pertanyaan rumor transfer terkini membutuhkan News Agent.",
        },
    ))
    examples.append(_ex(
        "Bandingkan jumlah kartu kuning pemain Real Madrid dan jelaskan aturan IFAB soal kartu kuning dan merah.",
        {
            "agents": ["stats", "rules"],
            "rules_query": "yellow card caution red card sending-off offences",
            "stats_queries": [
                {"query_type": "team_top_players", "league": "La Liga", "target": "Real Madrid", "metric": "yellow_cards"}
            ],
            "news_query": None,
            "reasoning": "Pertanyaan gabungan statistik kartu kuning Real Madrid dan aturan kartu IFAB.",
        },
    ))
    examples.append(_ex(
        "Siapa pemain paling sering offside di Top 5 liga Eropa dan jelaskan aturan posisi offside IFAB.",
        {
            "agents": ["stats", "rules"],
            "rules_query": "offside position offence IFAB",
            "stats_queries": [
                {"query_type": "league_leaderboard", "league": None, "target": None, "metric": "offsides"}
            ],
            "news_query": None,
            "reasoning": "Pertanyaan gabungan statistik offside lintas liga dan aturan offside IFAB.",
        },
    ))
    examples.append(_ex(
        "Analisis posisi Barcelona di La Liga, berita terbarunya minggu ini, dan aturan VAR untuk penalti.",
        {
            "agents": ["stats", "news", "rules"],
            "rules_query": "VAR protocol penalty kick review",
            "stats_queries": [
                {"query_type": "standings", "league": "La Liga", "target": "Barcelona", "metric": "goals"}
            ],
            "news_query": "Barcelona latest news injury match",
            "reasoning": "Pertanyaan kompleks membutuhkan 3 agen paralel: Stats, News, dan Rules.",
        },
    ))

    return examples


def main() -> None:
    examples = build_examples()
    random.Random(42).shuffle(examples)

    split_idx = max(1, int(len(examples) * 0.85))
    train_data = examples[:split_idx]
    val_data = examples[split_idx:]

    train_path = OUT_DIR / "router_train.jsonl"
    val_path = OUT_DIR / "router_val.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for row in train_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for row in val_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[OK] Generated {len(train_data)} train -> {train_path}")
    print(f"[OK] Generated {len(val_data)} val   -> {val_path}")


if __name__ == "__main__":
    main()
