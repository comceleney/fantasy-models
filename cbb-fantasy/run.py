"""
Forward projections for a 12-team Fantrax college basketball league.

python3 -I run.py <cbb_data dir> <fantrax players.csv> <out dir> [as_of YYYY-MM-DD]

Writes:
  board.csv          every matched player: per-game talent projection, availability, this/next week
  games.csv          every projected player-game in the window (opponent, P10/P50/P90)
  team_rankings.csv  league teams: per-game lineup strength and weekly totals with daily lineups
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import data as D
import model as M

SLOTS = ["G"] * 5 + ["F"] * 5 + ["C"] * 3 + ["Flx"] * 3
NON_D1_FP_MULT = 1.17   # measured 1.24 on 35 Fantrax-vs-API player-games, shrunk toward 1 (n/(n+15))
QBINS = [0, 6, 10, 14, 18, 22, 26, 60]


def quantile_table(path):
    q = json.load(open(path))
    return np.array([[q[str(i)]["10"], q[str(i)]["50"], q[str(i)]["90"]] for i in range(len(q))])


def weeks(as_of):
    """Fantrax-style Mon-Sun scoring periods: the rest of the current one, then the next."""
    a = pd.Timestamp(as_of)
    end1 = a + pd.Timedelta(days=6 - a.weekday())
    return [("this_week", a, end1), ("next_week", end1 + pd.Timedelta(days=1), end1 + pd.Timedelta(days=7))]


def main(cbbdir, fxpath, out, as_of=None):
    os.makedirs(out, exist_ok=True)
    P = M.DEFAULTS
    L = D.add_margin(D.player_games(os.path.join(cbbdir, "player_games.csv")))
    T = D.team_games(os.path.join(cbbdir, "team_games.csv"))
    G = D.schedule(os.path.join(cbbdir, "games.csv"))
    as_of = pd.Timestamp(as_of) if as_of else L.date.max() + pd.Timedelta(days=1)
    L = L[L.date < as_of]
    H = L[L["min"] > 0]

    R = M.fit_ratings(M.offdef_table(T), P, as_of)
    st = M.player_state(H, R, P)
    av = M.avail_features(H)
    tab = M.fit_avail(H)
    av["p_play"] = M.predict_avail(av, tab)
    Q = quantile_table(os.path.join(os.path.dirname(__file__), "quantiles.json"))
    d1 = set(T.teamId)

    # ---- upcoming player-games
    W = weeks(as_of)
    sched = G[(G.date >= W[0][1]) & (G.date <= W[1][2]) & (G.status != "final")]
    side = pd.concat([
        pd.DataFrame(dict(gameId=sched.id, date=sched.date, teamId=sched.homeTeamId, oppId=sched.awayTeamId, opp=sched.awayTeam,
                          home=~sched.neutralSite.astype(bool), neutral=sched.neutralSite.astype(bool))),
        pd.DataFrame(dict(gameId=sched.id, date=sched.date, teamId=sched.awayTeamId, oppId=sched.homeTeamId, opp=sched.homeTeam,
                          home=False, neutral=sched.neutralSite.astype(bool)))])
    side = side[side.teamId.isin(d1)]
    pg = side.merge(av[["teamId", "aid", "p_play", "miss_streak"]], on="teamId")
    pg = pg[pg.aid.isin(st.index)].reset_index(drop=True)
    e = M.project_games(st, pg[["aid", "teamId", "oppId", "home", "neutral"]], R, P)
    # team-minutes constraint, partially applied (exponent tuned out of sample)
    tot = (pg.p_play * e.p_min).groupby([pg.gameId, pg.teamId]).transform("sum")
    scale = (P["team_minutes"] / tot) ** P["minutes_norm"]
    for c in e.columns:
        e[c] = e[c] * scale.values
    nd = ~pg.oppId.isin(d1)
    for c in [c for c in e.columns if c != "p_min"]:
        e.loc[nd, c] = e.loc[nd, c] * NON_D1_FP_MULT
    pg = pd.concat([pg, e], axis=1)
    pg["non_d1_opp"] = nd
    qi = np.clip(np.digitize(pg.p_fp, QBINS) - 1, 0, len(Q) - 1)
    pg["p10"] = np.maximum(pg.p_fp + Q[qi, 0], 0)
    pg["p90"] = pg.p_fp + Q[qi, 2]
    pg["exp_fp"] = pg.p_play * pg.p_fp
    sd_play = (Q[qi, 2] - Q[qi, 0]) / 2.563
    pg["var"] = pg.p_play * sd_play ** 2 + pg.p_play * (1 - pg.p_play) * pg.p_fp ** 2
    for name, a, b in W:
        pg.loc[(pg.date >= a) & (pg.date <= b), "week"] = name

    # ---- per-game talent: neutral court, average opponent, league pace
    neu = pd.DataFrame(dict(aid=st.index, teamId=st.teamId.values, oppId=-1, home=False, neutral=True))
    en = M.project_games(st, neu, R, P)
    talent = pd.DataFrame(dict(aid=st.index, talent_fpg=en.p_fp.values, p_min=en.p_min.values,
                               p_pts=en.p_pts.values, p_reb=en.p_reb.values, p_ast=en.p_ast.values,
                               p_stl=en.p_stl.values, p_blk=en.p_blk.values, p_to=en.p_to.values,
                               usg_tsa_per40=(st.r_tsa * R["pace"]["lg"]).values, pts_per_tsa=st.r_ppt.values,
                               games=st.n.values, team=st.team.values))

    # ---- join to Fantrax
    fx = pd.read_csv(fxpath)
    fx = fx[fx.GP > 0]
    fx = D.apply_overrides(D.fuzzy_fill(D.match_fantrax(fx, L), L))
    fx = fx.sort_values("FPts", ascending=False)
    fx = fx[fx.aid.isna() | ~fx.aid.duplicated(keep="first")]
    b = fx[["Player", "Team", "Position", "Status", "GP", "FP/G", "aid"]].merge(talent, on="aid", how="left")
    a1 = av.drop_duplicates("aid", keep="last").set_index("aid")
    b["p_play"] = b.aid.map(a1.p_play)
    b["missed_last"] = b.aid.map(a1.miss_streak)
    for name, _, _ in W:
        w = pg[pg.week == name].groupby("aid")
        b[name + "_games"] = b.aid.map(w.size()).fillna(0).astype(int)
        b[name + "_fp"] = b.aid.map(w.exp_fp.sum()).fillna(0)
        sd = np.sqrt(b.aid.map(w["var"].sum()).fillna(0))
        b[name + "_p10"] = np.maximum(b[name + "_fp"] - 1.2816 * sd, 0)
        b[name + "_p90"] = b[name + "_fp"] + 1.2816 * sd
        b[name + "_opps"] = b.aid.map(w.apply(lambda q: ", ".join(
            ("vs " if h else ("@ " if not n else "n ")) + o for o, h, n in zip(q.opp, q.home, q.neutral))))
    b["unmatched"] = b.aid.isna()
    b["Status"] = b.Status.where(~b.Status.astype(str).str.startswith("W"), "Waivers")
    b = b.sort_values("talent_fpg", ascending=False)
    b.insert(0, "rank", range(1, len(b) + 1))
    b.to_csv(os.path.join(out, "board.csv"), index=False, float_format="%.2f")
    pg.merge(fx[["aid", "Player", "Status", "Position"]], on="aid").to_csv(os.path.join(out, "games.csv"), index=False, float_format="%.2f")

    # ---- team rankings: lineup strength per game, and weekly totals with daily lineups
    ros = b[~b.Status.isin(["FA", "Waivers"]) & b.aid.notna()]
    rows = []
    for team, g in ros.groupby("Status"):
        rec = dict(team=team, players=len(g))
        rec["lineup_talent"] = best16(g.talent_fpg.fillna(0).values, g.Position.values)
        gp = pg[pg.aid.isin(g.aid)].merge(g[["aid", "Position"]], on="aid")
        for name, _, _ in W:
            tot = 0.0
            for _, day in gp[gp.week == name].groupby("date"):
                tot += best16(day.exp_fp.values, day.Position.values)
            rec[name] = tot
            rec[name + "_games"] = int((gp.week == name).sum())
        rows.append(rec)
    tr = pd.DataFrame(rows).sort_values("lineup_talent", ascending=False)
    tr.to_csv(os.path.join(out, "team_rankings.csv"), index=False, float_format="%.1f")
    return b, pg, tr, R


def best16(vals, positions):
    """Max sum filling G5/F5/C3/Flx3 from players with values (Fantrax eligibility strings)."""
    n = len(vals)
    if n == 0:
        return 0.0
    cost = np.full((n, len(SLOTS)), 1e6)
    for i, (v, p) in enumerate(zip(vals, positions)):
        for j, s in enumerate(SLOTS):
            if s == "Flx" or s in str(p):
                cost[i, j] = -v
    ri, ci = linear_sum_assignment(cost)
    return float(-cost[ri, ci][cost[ri, ci] < 1e5].sum())


if __name__ == "__main__":
    main(*sys.argv[1:])
