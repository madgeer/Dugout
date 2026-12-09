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
        df["pts_per_mp"] = pd.to_numeric(df["pts_per_mp"], errors="coerce").fillna(0.0).round(2)

    df.to_csv(out_path, index=False)
    print(f"[OK] standings.csv tersimpan ({len(df)} tim)")


if __name__ == "__main__":
    clean_standings()