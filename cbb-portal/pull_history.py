"""Pull multi-season data for the portal model (about 30 API calls) and repair 2022-23 team ratings.

    CBBD_KEY="..." python3 pull_history.py [first_season] [last_season]

Seasons are labeled by spring year (2026 = 2025-26). Writes ./hist/*.json.
The API's 2023 adjusted ratings are compressed (SD ~3 vs ~12 in other years), so 2023 is rebuilt from
game scores with a ridge offense/defense model; the same method reproduces the API's 2024 net ratings
at r = 0.9986.
"""
import datetime as dt, json, os, sys, time, urllib.parse, urllib.request
import numpy as np
import pandas as pd

KEY = os.environ.get("CBBD_KEY") or sys.exit("Set CBBD_KEY")
BASE = "https://api.collegebasketballdata.com"
OUT = "hist"
os.makedirs(OUT, exist_ok=True)


def get(path, **params):
    req = urllib.request.Request(f"{BASE}/{path}?{urllib.parse.urlencode(params)}",
                                 headers={"Authorization": f"Bearer {KEY}"})
    for i in range(3):
        try:
            return json.load(urllib.request.urlopen(req, timeout=120))
        except Exception as e:
            print("  retry", path, e); time.sleep(5 * (i + 1))
    raise SystemExit(f"failed: {path} {params}")


def games(season):
    rows, seen = [], set()
    d, end = dt.date(season - 1, 11, 1), dt.date(season, 4, 10)
    while d <= end:
        e = min(d + dt.timedelta(days=20), end)
        for g in get("games", season=season, startDateRange=d.isoformat(), endDateRange=(e + dt.timedelta(days=2)).isoformat()):
            if g["id"] not in seen:
                seen.add(g["id"]); rows.append(g)
        d = e + dt.timedelta(days=1); time.sleep(0.5)
    return rows


def rebuild_ratings(season, lam=2.0):
    g = pd.DataFrame(json.load(open(f"{OUT}/games_{season}.json")))
    g = g[(g.status == "final") & g.homePoints.notna() & g.awayPoints.notna()]
    T = pd.json_normalize(json.load(open(f"{OUT}/stats_team_season_{season}.json")), sep="_")
    A = pd.DataFrame(json.load(open(f"{OUT}/ratings_adjusted_{season}.json")))
    d1 = set(A.teamId)
    g = g[g.homeTeamId.isin(d1) & g.awayTeamId.isin(d1)]
    pace = T.set_index("teamId").pace
    p = ((g.homeTeamId.map(pace).fillna(68) + g.awayTeamId.map(pace).fillna(68)) / 2).values
    ids = pd.Index(sorted(d1)); n, m = len(ids), len(g)
    ih, ia = ids.get_indexer(g.homeTeamId), ids.get_indexer(g.awayTeamId)
    neu = g.neutralSite.values.astype(bool)
    X = np.zeros((2 * m, 2 * n + 1))
    y = np.concatenate([g.homePoints.values / p * 100, g.awayPoints.values / p * 100])
    X[np.arange(m), ih] = 1; X[np.arange(m), n + ia] = 1; X[np.arange(m), 2 * n] = np.where(neu, 0, 0.5)
    X[m + np.arange(m), ia] = 1; X[m + np.arange(m), n + ih] = 1; X[m + np.arange(m), 2 * n] = np.where(neu, 0, -0.5)
    b = np.linalg.solve(X.T @ X + np.diag([lam] * (2 * n) + [0]), X.T @ (y - y.mean()))
    o, dd = pd.Series(b[:n], index=ids), pd.Series(b[n:2 * n], index=ids)
    o, dd = o - o.mean(), dd - dd.mean()
    lvl = A.offensiveRating.mean()
    r = pd.DataFrame(dict(teamId=ids, offensiveRating=lvl + o.values, defensiveRating=lvl + dd.values, netRating=(o - dd).values))
    r = r.merge(A[["teamId", "team", "conference", "season"]], on="teamId")
    json.dump(r.to_dict("records"), open(f"{OUT}/ratings_adjusted_{season}.json", "w"))


if __name__ == "__main__":
    a, b = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2021, dt.date.today().year + (dt.date.today().month >= 10))
    for s in range(a, b + 1):
        for ep in ["stats/player/season", "stats/team/season", "ratings/adjusted", "teams/roster"]:
            json.dump(get(ep, season=s), open(f"{OUT}/{ep.replace('/', '_')}_{s}.json", "w"))
            print(ep, s); time.sleep(1)
    if a <= 2023 <= b:
        json.dump(games(2023), open(f"{OUT}/games_2023.json", "w"))
        rebuild_ratings(2023)
        print("rebuilt 2023 ratings")
