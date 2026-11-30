"""
Pull CollegeBasketballData.com data for the CBB fantasy model.

Run on your own computer (Python 3.8+, no installs needed):
    Mac/Linux:  CBBD_KEY="your-key" python3 cbb_pull.py
    Windows:    set CBBD_KEY=your-key && python cbb_pull.py

Writes four CSVs to ./cbb_data/ . Upload all four back to Claude.
  player_games.csv  one row per player per game (game logs: backtesting, recent form)
  games.csv         full season schedule incl. future games (games-per-week, opponents)
  ratings.csv       adjusted team efficiency ratings (strength of schedule)
  team_games.csv    team box scores per game (pace / possessions)
"""
import csv, json, os, sys, time, datetime as dt, urllib.request, urllib.parse, urllib.error

KEY = os.environ.get("CBBD_KEY")
if not KEY:
    sys.exit("Set CBBD_KEY to your API key first.")
BASE = "https://api.collegebasketballdata.com"
SEASON = 2027            # 2026-27 season (CBBD labels seasons by the spring year)
START = dt.date(2026, 11, 1)
TODAY = dt.date.today()
OUT = "cbb_data"
os.makedirs(OUT, exist_ok=True)


def get(path, **params):
    url = f"{BASE}/{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {KEY}", "Accept": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(5 * (attempt + 1)); continue
            print(f"  ! {e.code} on {path} {params}: {e.read()[:200]!r}")
            return []
        except Exception as e:
            print(f"  ! {e} on {path}"); time.sleep(2)
    return []


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "_"))
        elif isinstance(v, list):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def write(name, rows):
    rows = [flatten(r) for r in rows]
    if not rows:
        print(f"{name}: no rows"); return
    cols = sorted({k for r in rows for k in r})
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def dedupe(rows, keys):
    seen, out = set(), []
    for r in rows:
        k = tuple(r.get(x) for x in keys)
        if k not in seen:
            seen.add(k); out.append(r)
    return out


def by_week(path):
    """Box-score endpoints cap results, so pull a week at a time."""
    rows, d = [], START
    while d <= TODAY:
        e = min(d + dt.timedelta(days=4), TODAY)
        # endDateRange is midnight UTC (evening US time), so overlap windows by 2 days and dedupe
        part = get(path, season=SEASON, startDateRange=d.isoformat(),
                   endDateRange=(e + dt.timedelta(days=2)).isoformat())
        print(f"  {path} {d}..{e}: {len(part)}")
        rows += part; d = e + dt.timedelta(days=1); time.sleep(0.5)
    return dedupe(rows, ("gameId", "teamId"))


def schedule():
    """The games endpoint caps at 3000 rows, so pull the full season (incl. future games) monthly."""
    rows, d, end = [], START, dt.date(SEASON, 4, 15)
    while d <= end:
        e = min(d + dt.timedelta(days=20), end)
        part = get("games", season=SEASON, startDateRange=d.isoformat(),
                   endDateRange=(e + dt.timedelta(days=2)).isoformat())
        print(f"  games {d}..{e}: {len(part)}")
        if len(part) >= 3000:
            print("  ! hit the 3000-row cap; narrow the window")
        rows += part; d = e + dt.timedelta(days=1); time.sleep(0.5)
    return dedupe(rows, ("id",))


print("schedule...");       write("games.csv", schedule())
print("ratings...");        write("ratings.csv", get("ratings/adjusted", season=SEASON))
print("team box scores..."); write("team_games.csv", by_week("games/teams"))
print("player box scores..."); write("player_games.csv", by_week("games/players"))
print(f"Done. Upload the files in ./{OUT}/")
