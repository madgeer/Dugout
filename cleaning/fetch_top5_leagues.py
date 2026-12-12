from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import urllib.request
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
STATS_DIR = BASE_DIR / "data" / "stats"

LEAGUES = {
    "esp.1": "La Liga",
    "eng.1": "Premier League",
    "ita.1": "Serie A",
    "ger.1": "Bundesliga",
    "fra.1": "Ligue 1",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (DugoutAI/1.0)"}


def _fetch_json(url: str, timeout: int = 20) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stats_list_to_dict(stats_list: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in stats_list or []:
        name = item.get("name")
        val = item.get("value")
        if name is not None and val is not None:
            try:
                out[name] = float(val)
            except (TypeError, ValueError):
                pass
    return out


def _fetch_team_roster_players(league_code: str, league_name: str, team_id: str, team_name: str) -> list[dict]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{league_code}/teams/{team_id}/roster"
    try:
        data = _fetch_json(url)
    except Exception as exc:
        print(f"  [WARN] Gagal mengambil roster {team_name} ({league_name}): {exc}")
        return []

    rows: list[dict] = []
    for athlete in data.get("athletes", []):
        stats_root = athlete.get("statistics") or {}
        categories = (stats_root.get("splits") or {}).get("categories") or []
        flat: dict[str, float] = {}
        for cat in categories:
            for s in cat.get("stats", []):
                name = s.get("name")
                val = s.get("value")
                if name is not None and val is not None:
                    try:
                        flat[name] = float(val)
                    except (TypeError, ValueError):
                        pass

        mp = int(flat.get("appearances", 0))
        sub_ins = int(flat.get("subIns", 0))
        starts = max(0, mp - sub_ins)
        goals = int(flat.get("totalGoals", 0))
        assists = int(flat.get("goalAssists", 0))
        total_shots = int(flat.get("totalShots", 0))
        shots_on_target = int(flat.get("shotsOnTarget", 0))
        offsides = int(flat.get("offsides", 0))
        fouls_committed = int(flat.get("foulsCommitted", 0))
        fouls_suffered = int(flat.get("foulsSuffered", 0))
        yellow_cards = int(flat.get("yellowCards", 0))
        red_cards = int(flat.get("redCards", 0))
        own_goals = int(flat.get("ownGoals", 0))
        saves = int(flat.get("saves", 0))
        shots_faced = int(flat.get("shotsFaced", 0))
        goals_conceded = int(flat.get("goalsConceded", 0))

        pos_raw = (athlete.get("position") or {}).get("abbreviation", "") or ""
        pos_map = {"G": "GK", "D": "DF", "M": "MF", "F": "FW"}
        pos = pos_map.get(pos_raw, pos_raw)

        nation_obj = athlete.get("citizenshipCountry") or {}
        nation = nation_obj.get("abbreviation") or athlete.get("citizenship") or ""

        age_val = athlete.get("age")
        try:
            age = int(age_val) if age_val is not None else 0
        except (TypeError, ValueError):
            age = 0

        shot_accuracy = round((shots_on_target / total_shots) * 100, 1) if total_shots > 0 else 0.0
        goal_conversion = round((goals / total_shots) * 100, 1) if total_shots > 0 else 0.0
        goals_per_mp = round(goals / mp, 2) if mp > 0 else 0.0
        assists_per_mp = round(assists / mp, 2) if mp > 0 else 0.0
        ga_per_mp = round((goals + assists) / mp, 2) if mp > 0 else 0.0
        denom = shots_faced if shots_faced > 0 else (saves + goals_conceded)
        save_pct = round((saves / denom) * 100, 1) if (pos_raw == "G" and denom > 0) else 0.0

        rows.append(
            {
                "league": league_name,
                "player": athlete.get("displayName", ""),
                "nation": nation,
                "pos": pos,
                "team": team_name,
                "age": age,
                "mp": mp,
                "starts": starts,
                "sub_ins": sub_ins,
                "goals": goals,
                "assists": assists,
                "goals_assists": goals + assists,
                "total_shots": total_shots,
                "shots_on_target": shots_on_target,
                "shot_accuracy": shot_accuracy,
                "goal_conversion": goal_conversion,
                "offsides": offsides,
                "fouls_committed": fouls_committed,
                "fouls_suffered": fouls_suffered,
                "yellow_cards": yellow_cards,
                "red_cards": red_cards,
                "own_goals": own_goals,
                "goals_per_mp": goals_per_mp,
                "assists_per_mp": assists_per_mp,
                "goals_assists_per_mp": ga_per_mp,
                "saves": saves,
                "shots_faced": shots_faced,
                "goals_conceded": goals_conceded,
                "save_pct": save_pct,
            }
        )
    return rows


def fetch_all_leagues() -> tuple[pd.DataFrame, pd.DataFrame]:
    standings_rows: list[dict] = []
    team_tasks: list[tuple[str, str, str, str]] = []

    for code, league_name in LEAGUES.items():
        print(f"[FETCH] Standings {league_name} ({code})...")
        url = f"https://site.api.espn.com/apis/v2/sports/soccer/{code}/standings"
        data = _fetch_json(url)
        season_name = (data.get("season") or {}).get("displayName", "")
        entries = data.get("children", [{}])[0].get("standings", {}).get("entries", [])
        for entry in entries:
            team = entry.get("team", {})
            team_id = str(team.get("id", ""))
            team_name = team.get("displayName", "")
            s = _stats_list_to_dict(entry.get("stats", []))

            mp = int(s.get("gamesPlayed", 0))
            pts = int(s.get("points", 0))
            gf = int(s.get("pointsFor", 0))
            ga = int(s.get("pointsAgainst", 0))
            gd = int(s.get("pointDifferential", gf - ga))
            w = int(s.get("wins", 0))
            d = int(s.get("ties", 0))
            l = int(s.get("losses", 0))
            rank = int(s.get("rank", 0))
            pts_per_mp = round(pts / mp, 2) if mp > 0 else 0.0

            standings_rows.append(
                {
                    "league": league_name,
                    "season": season_name,
                    "rank": rank,
                    "team": team_name,
                    "mp": mp,
                    "w": w,
                    "d": d,
                    "l": l,
                    "gf": gf,
                    "ga": ga,
                    "gd": gd,
                    "pts": pts,
                    "pts_per_mp": pts_per_mp,
                    "gf_per_mp": round(gf / mp, 2) if mp > 0 else 0.0,
                    "ga_per_mp": round(ga / mp, 2) if mp > 0 else 0.0,
                }
            )
            if team_id:
                team_tasks.append((code, league_name, team_id, team_name))

    print(f"[FETCH] Mengambil roster & statistik pemain untuk {len(team_tasks)} tim (paralel)...")
    player_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(_fetch_team_roster_players, code, lname, tid, tname)
            for code, lname, tid, tname in team_tasks
        ]
        for fut in as_completed(futures):
            player_rows.extend(fut.result())

    df_standings = pd.DataFrame(standings_rows).sort_values(
        by=["league", "rank"], ascending=[True, True]
    ).reset_index(drop=True)

    df_players = pd.DataFrame(player_rows)
    if not df_players.empty:
        # Filter pemain yang sudah punya minimal 1 penampilan atau tetap simpan semua yang ada
        df_players = df_players.sort_values(
            by=["league", "goals", "assists", "mp"], ascending=[True, False, False, False]
        ).reset_index(drop=True)

        # Tambahkan top_scorer & goalkeeper utama ke standings
        top_scorers: dict[tuple[str, str], str] = {}
        top_gks: dict[tuple[str, str], str] = {}
        for (lname, tname), grp in df_players.groupby(["league", "team"]):
            scorers = grp.sort_values(by=["goals", "assists", "mp"], ascending=[False, False, False])
            if not scorers.empty and scorers.iloc[0]["goals"] > 0:
                best = scorers.iloc[0]
                top_scorers[(lname, tname)] = f"{best['player']} - {int(best['goals'])}"
            else:
                top_scorers[(lname, tname)] = "-"

            gks = grp[grp["pos"] == "GK"].sort_values(by=["mp", "saves"], ascending=[False, False])
            if not gks.empty and gks.iloc[0]["mp"] > 0:
                top_gks[(lname, tname)] = str(gks.iloc[0]["player"])
            else:
                top_gks[(lname, tname)] = "-"

        df_standings["top_scorer"] = df_standings.apply(
            lambda r: top_scorers.get((r["league"], r["team"]), "-"), axis=1
        )
        df_standings["goalkeeper"] = df_standings.apply(
            lambda r: top_gks.get((r["league"], r["team"]), "-"), axis=1
        )

    return df_standings, df_players


def main() -> None:
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    df_standings, df_players = fetch_all_leagues()

    standings_path = STATS_DIR / "standings.csv"
    players_path = STATS_DIR / "player_stats.csv"

    df_standings.to_csv(standings_path, index=False)
    df_players.to_csv(players_path, index=False)

    print(f"\n[OK] standings.csv tersimpan: {len(df_standings)} tim dari {df_standings['league'].nunique()} liga")
    print(f"[OK] player_stats.csv tersimpan: {len(df_players)} pemain dari {df_players['league'].nunique()} liga")
    print("\nTop 5 Pencetak Gol Lintas Liga:")
    print(
        df_players.sort_values(by=["goals", "assists"], ascending=[False, False])
        .head(5)[["league", "player", "team", "mp", "goals", "assists", "total_shots", "shots_on_target"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
