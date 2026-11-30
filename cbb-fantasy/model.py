"""
cbbproj v2: game-level fantasy projections for Zack's CBB League.

Per player-game:
  FP = sum_s w_s * E[s]
  E[s] = minutes * (pace/40) * rate_s * opp_s * home_s           (counting stats per on-court possession)
  E[pts] = minutes * (pace/40) * tsa_rate * opp_tsa * ppt * opp_ppt   (shot volume x points per shot)

- minutes: recency-weighted mean of the player's games, shrunk toward his role (position x starter),
  adjusted for expected blowout margin (starters sit in lopsided games).
- rates: recency-weighted, opponent-deflated rates per possession, shrunk toward a role prior with
  pseudo-possessions k_s tuned out of sample.
- opponent/pace: multiplicative offense/defense ratings per stat and additive pace ratings, fit from
  box scores on games before the projection date only, shrunk toward league average.
Every parameter is chosen by walk-forward error on early dates and graded on later ones.
"""
import numpy as np
import pandas as pd

STATS = ["tsa", "ppt", "reb", "ast", "stl", "blk", "to"]
W = dict(pts=1.0, reb=1.25, ast=1.5, stl=2.0, blk=2.0, to=-1.0)

DEFAULTS = dict(
    h_min=4.0, k_min=0.25,         # minutes: half-life (games), pseudo-games toward role prior
    h_rate=4.0,                     # rates: half-life (games)
    k=dict(tsa=60, ppt=300, reb=100, ast=100, stl=400, blk=100, to=250),   # pseudo-possessions (ppt: pseudo-attempts)
    lam=dict(pts=2.0, reb=4.0, ast=2.0, stl=8.0, blk=4.0, to=4.0, tsa=4.0, pace=2.0),  # ridge penalties (tuned)
    period_days=4, lam_period=2.0,      # league drift: one level per 4-day block
    use_opp=True, use_pace=True, use_margin=True, margin_sd=25.0, use_home=True, lam_home=600.0,
    minutes_norm=0.5, team_minutes=200.0,   # scale each team's expected rotation toward 200 minutes
)


def grp(pos):
    p = str(pos or "")
    return "C" if "C" in p else ("F" if "F" in p else "G")


# ---------------------------------------------------------------- opponent / pace ratings
def offdef_table(T):
    """One row per (game, offense): offense's production and possessions, with defense id."""
    a = T.rename(columns={"oppId": "defId", "teamId": "offId"})
    # T's alw_* are what the row team's opponent produced, i.e. offense = opponent, defense = row team
    off = pd.DataFrame(dict(gameId=a.gameId, date=a.date, offId=a.defId, defId=a.offId, poss=a.opp_poss, gmin=a.gmin,
                            hloc=np.where(a.neutral.astype(bool), 0, np.where(a.home.astype(bool), -1, 1))))
    for s in ["pts", "reb", "ast", "stl", "blk", "to", "tsa"]:
        off[s] = a["alw_" + s]
    off = off.drop_duplicates(["gameId", "offId"])
    return off


def _ridge_fit(cols, y, lam_by_block, covar=None):
    """Generic ridge. cols: list of (block_name, index_array, ids_index, sign); entries sharing a
    block name share that block's effects (e.g. both teams' pace). Returns {block: Series}."""
    blocks = {}
    for name, _, ids, _ in cols:
        blocks.setdefault(name, ids)
    names = list(blocks)
    offs = dict(zip(names, np.cumsum([0] + [len(blocks[k]) for k in names])[:-1]))
    n, m = sum(len(v) for v in blocks.values()), len(y)
    X = np.zeros((m, n + (1 if covar else 0)))
    for name, idx, ids, sign in cols:
        X[np.arange(m), offs[name] + idx] += sign
    pen = np.concatenate([np.full(len(blocks[k]), lam_by_block[k]) for k in names])
    if covar:
        X[:, n] = covar[1]
        pen = np.append(pen, covar[2])
    b = np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)
    out = {k: pd.Series(b[offs[k]:offs[k] + len(blocks[k])], index=blocks[k]) for k in names}
    if covar:
        out[covar[0]] = pd.Series([b[n]])
    return out


def _bucket(dates, before, width):
    return ((pd.Timestamp(before) - dates).dt.days.values - 1) // width  # 0 = most recent bucket


def fit_ratings(OD, P, before):
    """Ridge ratings using games strictly before `before`:
       log(stat per possession) = mu + off_team + def_team + period
       pace per 40               = mu + team_a + team_b + period
    `period` is a level per block of days (league drift early in the season); projections use the
    most recent block's level. Factors are stored relative to that current league level."""
    # skip team-games with incomplete box scores (the API occasionally returns points only)
    d = OD[(OD.date < before)].dropna(subset=["poss", "pts", "reb", "ast", "stl", "blk", "to", "tsa"])
    d = d[d.poss > 0].reset_index(drop=True)
    teams = pd.Index(pd.unique(np.concatenate([d.offId.values, d.defId.values])))
    io, idf = teams.get_indexer(d.offId), teams.get_indexer(d.defId)
    bk = _bucket(d.date, before, P["period_days"])
    bids = pd.Index(np.unique(bk))
    ib = bids.get_indexer(bk)
    out = {}
    hl = d.hloc.values
    for s in ["pts", "reb", "ast", "stl", "blk", "to", "tsa"]:
        y = np.log((d[s].values + 0.5) / d.poss.values)
        mu = y.mean()
        # home effect as a covariate: one coefficient, applied +1 home / -1 away / 0 neutral
        cols = [("off", io, teams, 1), ("def", idf, teams, 1), ("per", ib, bids, 1)]
        e = _ridge_fit(cols, y - mu, dict(off=P["lam"][s], **{"def": P["lam"][s]}, per=P["lam_period"]),
                       covar=("home", hl, P["lam_home"]))
        fo, fd = np.exp(e["off"]), np.exp(e["def"])
        cur = e["per"].get(0, e["per"].iloc[np.argmin(bids)])
        # level at the current period, calibrated for the +0.5 smoothing / log bias on recent games
        rec = bk == bk.min()
        pred = np.exp(mu + cur + e["home"].iloc[0] * hl[rec]) * fo.reindex(d.offId[rec]).values * fd.reindex(d.defId[rec]).values * d.poss[rec].values
        lvl = np.exp(mu + cur) * d[s][rec].sum() / pred.sum()
        out[s] = dict(lg=lvl, off=fo, de=fd, home=float(e["home"].iloc[0]))
    p40 = (d.poss / d.gmin * 40).values
    mu = p40.mean()
    e = _ridge_fit([("t", io, teams, 1), ("t", idf, teams, 1), ("per", ib, bids, 1)], p40 - mu,
                   dict(t=P["lam"]["pace"], per=P["lam_period"]))
    cur = e["per"].get(0, e["per"].iloc[np.argmin(bids)])
    out["pace"] = dict(lg=mu + cur, r=e["t"] / 1.0)
    return out


def opp_factor(R, s, oppId):
    return R[s]["de"].reindex(oppId).fillna(1.0).values


def exp_pace(R, teamId, oppId):
    p = R["pace"]
    return p["lg"] + p["r"].reindex(teamId).fillna(0).values + p["r"].reindex(oppId).fillna(0).values


def exp_margin(R, teamId, oppId):
    """Expected point margin per 70 possessions from pts off/def ratings."""
    s = R["pts"]
    lg = s["lg"]
    mine = lg * s["off"].reindex(teamId).fillna(1).values * s["de"].reindex(oppId).fillna(1).values
    theirs = lg * s["off"].reindex(oppId).fillna(1).values * s["de"].reindex(teamId).fillna(1).values
    return (mine - theirs) * 70


# ---------------------------------------------------------------- player state
def player_state(H, R, P):
    """H: a player's games before the projection date (sorted). Returns per-player projected
    minutes and per-possession rates (neutral opponent)."""
    H = H.copy()
    H["grp"] = H.pos.map(grp)
    H["poss"] = H["min"] * H.pace.fillna(R["pace"]["lg"]) / 40.0
    # deflate each game's stats by that game's opponent
    if P["use_opp"]:
        hf = np.where(H.neutral.fillna(False).values.astype(bool), 0.0, np.where(H.home.fillna(False).values.astype(bool), 1.0, -1.0))
        for s in ["pts", "reb", "ast", "stl", "blk", "to", "tsa"]:
            H["adj_" + s] = H[s] / opp_factor(R, s, H.oppId) / (np.exp(R[s].get("home", 0.0) * hf) if P.get("deflate_home", True) and P["use_home"] else 1.0)
    else:
        for s in ["pts", "reb", "ast", "stl", "blk", "to", "tsa"]:
            H["adj_" + s] = H[s]
    H = H.sort_values(["aid", "date"])
    H["age"] = H.groupby("aid").cumcount(ascending=False)
    H["wm"] = 0.5 ** (H.age / P["h_min"])
    H["wr"] = 0.5 ** (H.age / P["h_rate"])

    g = H.groupby("aid")
    last = g.tail(1).set_index("aid")
    st = pd.DataFrame(index=last.index)
    st["grp"] = last.grp
    st["starter_last"] = last.starter
    st["team"] = last.team
    st["teamId"] = last.teamId
    st["name"] = last.name
    st["n"] = g.size()
    st["last_date"] = last.date

    # blowout effect: within-player slope of minutes on final |margin|, separately for starters/bench
    M0 = 12.0
    b = {True: 0.0, False: 0.0}
    if P["use_margin"] and "am" in H:
        for sflag in (True, False):
            q = H[(H.starter == sflag) & H.am.notna()]
            dm = q["min"] - q.groupby("aid")["min"].transform("mean")
            da = q.am - q.groupby("aid").am.transform("mean")
            b[sflag] = float((dm * da).sum() / max((da ** 2).sum(), 1e-9))
        H["min_n"] = H["min"] - np.where(H.starter, b[True], b[False]) * (H.am.fillna(M0) - M0)
    else:
        H["min_n"] = H["min"]
    st.attrs["b"] = b
    # minutes with role prior (position x started last game)
    H["wmin"] = H.wm * H["min_n"]
    sw = g.agg(wsum=("wm", "sum"), wmin=("wmin", "sum"))
    role = H[H.age == 0].groupby(["grp", "starter"])["min_n"].mean()
    prior_m = pd.Series([role.get((a, b), H["min"].mean()) for a, b in zip(st.grp, st.starter_last)], index=st.index)
    st["p_min"] = (sw.wmin + P["k_min"] * prior_m) / (sw.wsum + P["k_min"])

    # rates per on-court possession, toward role prior (position x minutes tier)
    H["tier"] = pd.cut(H.groupby("aid")["min"].transform("mean"), [-1, 12, 22, 30, 60], labels=False)
    st["tier"] = pd.cut(st.p_min, [-1, 12, 22, 30, 60], labels=False)
    for s in ["reb", "ast", "stl", "blk", "to", "tsa"]:
        H["wx"] = H.wr * H["adj_" + s]
        H["wp"] = H.wr * H.poss
        a = H.groupby("aid").agg(x=("wx", "sum"), p=("wp", "sum"))
        pri = H.groupby(["grp", "tier"]).apply(lambda q: q["adj_" + s].sum() / max(q.poss.sum(), 1e-9))
        pr = pd.Series([pri.get((a_, b_), np.nan) for a_, b_ in zip(st.grp, st.tier)], index=st.index)
        pr = pr.fillna(H["adj_" + s].sum() / H.poss.sum())
        st["r_" + s] = (a.x + P["k"][s] * pr) / (a.p + P["k"][s])
    # points per shot attempt (opponent-deflated as pts/tsa ratio of factors)
    H["wpts"] = H.wr * H.adj_pts
    H["wtsa"] = H.wr * H.adj_tsa
    a = H.groupby("aid").agg(x=("wpts", "sum"), p=("wtsa", "sum"))
    pri = H.groupby("grp").apply(lambda q: q.adj_pts.sum() / max(q.adj_tsa.sum(), 1e-9))
    pr = st.grp.map(pri)
    st["r_ppt"] = (a.x + P["k"]["ppt"] * pr) / (a.p + P["k"]["ppt"])
    return st


def project_games(st, games, R, P):
    """games: rows with aid, teamId, oppId, home(bool), neutral(bool). Returns expected stats and FP."""
    x = games.join(st, on="aid", rsuffix="_st")
    pace = exp_pace(R, x.teamId, x.oppId) if P["use_pace"] else np.full(len(x), R["pace"]["lg"])
    mins = x.p_min.values.copy()
    if P["use_margin"]:
        from scipy.stats import norm as _n
        mu = exp_margin(R, x.teamId, x.oppId)
        sd = P["margin_sd"]
        eabs = sd * np.sqrt(2 / np.pi) * np.exp(-mu ** 2 / (2 * sd ** 2)) + mu * (1 - 2 * _n.cdf(-mu / sd))
        b = st.attrs.get("b", {True: 0.0, False: 0.0})
        starter = x.starter_last.fillna(False).values.astype(bool)
        mins = np.clip(mins + np.where(starter, b[True], b[False]) * (eabs - 12.0), 0, 40)
    hf = np.where(x.neutral.fillna(False).values.astype(bool), 0.0, np.where(x.home.fillna(False).values.astype(bool), 1.0, -1.0))
    hfac = (lambda s: np.exp(R[s].get("home", 0.0) * hf)) if P["use_home"] else (lambda s: 1.0)
    poss = mins * pace / 40.0
    of = (lambda s: opp_factor(R, s, x.oppId)) if P["use_opp"] else (lambda s: 1.0)
    e = pd.DataFrame(index=x.index)
    e["p_min"] = mins
    e["p_tsa"] = poss * x.r_tsa.values * of("tsa") * hfac("tsa")
    e["p_pts"] = e.p_tsa * x.r_ppt.values * (of("pts") / of("tsa") if P["use_opp"] else 1.0) * (hfac("pts") / hfac("tsa"))
    for s in ["reb", "ast", "stl", "blk", "to"]:
        e["p_" + s] = poss * x["r_" + s].values * of(s) * hfac(s)
    e["p_fp"] = sum(W[s] * e["p_" + s] for s in W)
    return e


# ---------------------------------------------------------------- availability
def avail_features(H):
    """For every player who has appeared for a team, features as of the team's next game:
    miss_streak (team games since he last played), share (share of team games played),
    last_min (minutes in his last appearance)."""
    tg = H.drop_duplicates(["gameId", "teamId"])[["gameId", "teamId", "date"]].sort_values("date")
    tg["k"] = tg.groupby("teamId").cumcount()
    nteam = tg.groupby("teamId").k.max() + 1
    a = H[H["min"] > 0].merge(tg[["gameId", "teamId", "k"]], on=["gameId", "teamId"])
    a = a.sort_values("k")
    g = a.groupby(["teamId", "aid"])
    f = pd.DataFrame(dict(lastk=g.k.max(), firstk=g.k.min(), n=g.k.size(), last_min=g["min"].last()))
    f = f.reset_index()
    f["nt"] = f.teamId.map(nteam)
    f["miss_streak"] = f.nt - 1 - f.lastk
    f["share"] = f.n / (f.nt - f.firstk)
    return f


def _avail_key(f):
    ms = np.clip(f.miss_streak.values, 0, 2)
    sh = np.digitize(f.share.values, [0.6, 0.99])
    lm = np.digitize(f.last_min.values, [8, 20])
    return ms * 9 + sh * 3 + lm


def fit_avail(H):
    """Empirical P(play next team game) by (miss streak, share played, last minutes) cell,
    from team-game sequences in H; cells shrunk toward their miss-streak level."""
    tg = H.drop_duplicates(["gameId", "teamId"])[["gameId", "teamId", "date"]].sort_values("date")
    rows = []
    for d in sorted(tg.date.unique())[1:]:
        f = avail_features(H[H.date < d])
        nxt = H[(H.date == d) & (H["min"] > 0)]
        f = f[f.teamId.isin(nxt.teamId)]
        if f.empty:
            continue
        f["played"] = f.set_index(["teamId", "aid"]).index.isin(nxt.set_index(["teamId", "aid"]).index)
        rows.append(f)
    A = pd.concat(rows)
    A["key"] = _avail_key(A)
    ms = np.clip(A.miss_streak.values, 0, 2)
    lvl = A.groupby(ms).played.mean()
    c = A.groupby("key").played.agg(["sum", "size"])
    base = pd.Series([lvl.get(k // 9, A.played.mean()) for k in c.index], index=c.index)
    return ((c["sum"] + 10 * base) / (c["size"] + 10)), lvl


def predict_avail(f, table):
    tab, lvl = table
    k = _avail_key(f)
    return pd.Series(k, index=f.index).map(tab).fillna(lvl.get(2, 0.3)).values
