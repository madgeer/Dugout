from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
STATS_DIR = BASE_DIR / "data" / "stats"


def clean_standings():
    raw_path = STATS_DIR / "standings.csv"
    out_path = STATS_DIR / "standings.csv"

    df = pd.read_csv(raw_path)
    if "Squad" not in df.columns and "team" in df.columns:
        print(f"[SKIP] standings.csv sudah bersih ({len(df)} tim)")
        return

    df = df[df["Squad"].notna() & (df["Squad"] != "Squad")].copy()

    cols_map = {
        "Rk": "rank",
        "Squad": "team",
        "MP": "mp",
        "W": "w",
        "D": "d",
        "L": "l",
        "GF": "gf",
        "GA": "ga",
        "GD": "gd",
        "Pts": "pts",
        "Pts/MP": "pts_per_mp",
        "Last 5": "last_5",
        "Attendance": "attendance",
        "Top Team Scorer": "top_scorer",
        "Goalkeeper": "goalkeeper",
    }
    available = {k: v for k, v in cols_map.items() if k in df.columns}
    df = df[list(available.keys())].rename(columns=available)

    int_cols = ["rank", "mp", "w", "d", "l", "gf", "ga", "gd", "pts", "attendance"]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    if "pts_per_mp" in df.columns:
        df["pts_per_mp"] = (
            pd.to_numeric(df["pts_per_mp"], errors="coerce").fillna(0.0).round(2)
        )

    df.to_csv(out_path, index=False)
    print(f"[OK] standings.csv tersimpan ({len(df)} tim)")


def clean_player_stats():
    raw_path = STATS_DIR / "player_stats.csv"
    out_path = STATS_DIR / "player_stats.csv"

    df_check = pd.read_csv(raw_path, nrows=1)
    if "player" in df_check.columns:
        df_existing = pd.read_csv(raw_path)
        print(f"[SKIP] player_stats.csv sudah bersih ({len(df_existing)} pemain)")
        return

    # Baris 0 adalah super-header kategori FBref, nama kolom asli ada di baris 1
    df = pd.read_csv(raw_path, header=1)

    # Buang baris header berulang di tengah tabel dan baris kosong
    df = df[df["Player"].notna() & (df["Player"] != "Player")].copy()

    cols_map = {
        "Player": "player",
        "Nation": "nation",
        "Pos": "pos",
        "Squad": "team",
        "Age": "age",
        "MP": "mp",
        "Starts": "starts",
        "Min": "minutes",
        "90s": "nineties",
        "Gls": "goals",
        "Ast": "assists",
        "G+A": "goals_assists",
        "G-PK": "non_penalty_goals",
        "PK": "pk_scored",
        "PKatt": "pk_attempted",
        "CrdY": "yellow_cards",
        "CrdR": "red_cards",
        "Gls.1": "goals_per_90",
        "Ast.1": "assists_per_90",
        "G+A.1": "goals_assists_per_90",
    }
    available = {k: v for k, v in cols_map.items() if k in df.columns}
    df = df[list(available.keys())].rename(columns=available)

    # Bersihkan format negara ("es ESP" -> "ESP")
    if "nation" in df.columns:
        df["nation"] = df["nation"].fillna("").astype(str).str.split().str[-1]

    # Bersihkan format usia ("24-110" -> 24)
    if "age" in df.columns:
        df["age"] = df["age"].astype(str).str.split("-").str[0]

    # Hapus tanda koma pada menit bermain ("1,240" -> 1240)
    if "minutes" in df.columns:
        df["minutes"] = df["minutes"].astype(str).str.replace(",", "", regex=False)

    int_cols = [
        "age",
        "mp",
        "starts",
        "minutes",
        "goals",
        "assists",
        "goals_assists",
        "non_penalty_goals",
        "pk_scored",
        "pk_attempted",
        "yellow_cards",
        "red_cards",
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    float_cols = ["nineties", "goals_per_90", "assists_per_90", "goals_assists_per_90"]
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).round(2)

    df.to_csv(out_path, index=False)
    print(f"[OK] player_stats.csv tersimpan ({len(df)} pemain)")


if __name__ == "__main__":
    clean_standings()
    clean_player_stats()