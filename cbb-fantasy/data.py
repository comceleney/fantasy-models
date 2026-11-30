"""Load CollegeBasketballData pulls into tidy tables."""
import json, re, unicodedata
import numpy as np
import pandas as pd

SC = dict(pts=1.0, reb=1.25, ast=1.5, stl=2.0, blk=2.0, to=-1.0)


def fp(df):
    return sum(w * df[c] for c, w in SC.items())


def player_games(path):
    p = pd.read_csv(path)
    rows = []
    for g in p.itertuples():
        for pl in json.loads(g.players):
            rows.append((g.gameId, g.startDate, g.team, g.teamId, g.opponent, g.opponentId, g.isHome,
                         g.neutralSite, g.gamePace, g.gameMinutes, pl["athleteId"], pl["name"],
                         pl.get("position"), bool(pl.get("starter")), pl.get("minutes") or 0,
                         pl.get("points") or 0, (pl.get("rebounds") or {}).get("total") or 0,
                         pl.get("assists") or 0, pl.get("steals") or 0, pl.get("blocks") or 0,
                         pl.get("turnovers") or 0, pl["fieldGoals"]["attempted"] or 0,
                         pl["freeThrows"]["attempted"] or 0))
    L = pd.DataFrame(rows, columns="gameId date team teamId opp oppId home neutral pace gmin aid name pos starter "
                                   "min pts reb ast stl blk to fga fta".split())
    L["date"] = pd.to_datetime(L.date, utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    L["gmin"] = L.gmin.replace(0, 40).fillna(40)
    L["fp"] = fp(L)
    L["tsa"] = L.fga + 0.44 * L.fta
    return L


def team_games(path):
    t = pd.read_csv(path)
    T = pd.DataFrame(dict(gameId=t.gameId, teamId=t.teamId, team=t.team, oppId=t.opponentId, opp=t.opponent,
                          date=pd.to_datetime(t.startDate, utc=True).dt.tz_convert("America/New_York")
                          .dt.normalize().dt.tz_localize(None),
                          home=t.isHome, neutral=t.neutralSite,
                          poss=t.teamStats_possessions, opp_poss=t.opponentStats_possessions,
                          gmin=t.gameMinutes.replace(0, 40).fillna(40), pace=t.pace))
    # stats the opponent produced against this team = what this team ALLOWED
    for s, col in dict(pts="points_total", reb="rebounds_total", ast="assists", stl="steals",
                       blk="blocks", to="turnovers_total").items():
        T["alw_" + s] = t["opponentStats_" + col]
    T["alw_tsa"] = t.opponentStats_fieldGoals_attempted + 0.44 * t.opponentStats_freeThrows_attempted
    return T


def schedule(path):
    g = pd.read_csv(path)
    g["date"] = pd.to_datetime(g.startDate, utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    return g


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'`\-]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def match_fantrax(fx, L):
    """Map Fantrax rows to API athlete ids by name; break ties by closest season PPG and GP."""
    agg = L[L["min"] > 0].groupby(["aid", "name", "team"]).agg(gp=("gameId", "nunique"), ppg=("pts", "mean"),
                                                                 rpg=("reb", "mean")).reset_index()
    agg["key"] = agg.name.map(norm)
    fx = fx.copy()
    fx["key"] = fx.Player.map(norm)
    out = []
    for r in fx.itertuples():
        c = agg[agg.key == r.key]
        if c.empty:
            out.append(None); continue
        d = (c.ppg - r.PTS).abs() + 0.5 * (c.rpg - r.REB).abs() + 0.5 * (c.gp - r.GP).abs()
        out.append(int(c.loc[d.idxmin(), "aid"]))
    fx["aid"] = out
    return fx


def fuzzy_fill(fx, L, cutoff=0.8, max_ppg_diff=2.5):
    """Second pass for unmatched rows: closest name by difflib, confirmed by matching PPG/RPG and GP."""
    import difflib
    agg = L[L["min"] > 0].groupby(["aid", "name"]).agg(gp=("gameId", "nunique"), ppg=("pts", "mean"),
                                                         rpg=("reb", "mean")).reset_index()
    agg["key"] = agg.name.map(norm)
    keys = agg.key.unique().tolist()
    fx = fx.copy()
    for i in fx.index[fx.aid.isna()]:
        r = fx.loc[i]
        cands = difflib.get_close_matches(norm(r.Player), keys, n=5, cutoff=cutoff)
        c = agg[agg.key.isin(cands)]
        c = c[((c.ppg - r.PTS).abs() < max_ppg_diff) & ((c.rpg - r.REB).abs() < 1.5) & ((c.gp - r.GP).abs() <= 1)]
        if len(c) == 1:
            fx.loc[i, "aid"] = int(c.aid.iloc[0])
            fx.loc[i, "api_name"] = c.name.iloc[0]
    return fx


# Hand-verified name differences between Fantrax and the API (same team, same games and stat lines).
OVERRIDES = {("Jacolb Cole", "GASt"): 6238, ("Mike Oberti", "Boston"): 2433,
             ("Aleksandar Gavalyugov", "SCla"): 5367, ("Michael James", "ASU"): 200603}


def apply_overrides(fx):
    fx = fx.copy()
    for (p, t), aid in OVERRIDES.items():
        fx.loc[(fx.Player == p) & (fx.Team == t), "aid"] = aid
    return fx


def add_margin(L):
    """Attach each team-game's final absolute margin (from player points, which cover both sides)."""
    tp = L.groupby(["gameId", "teamId"]).pts.sum().rename("tp").reset_index()
    op = tp.rename(columns={"teamId": "oppId", "tp": "opp_tp"})
    L = L.drop(columns=[c for c in ("tp", "opp_tp", "am") if c in L]).merge(tp, on=["gameId", "teamId"]).merge(op, on=["gameId", "oppId"], how="left")
    L["am"] = (L.tp - L.opp_tp).abs()
    return L
