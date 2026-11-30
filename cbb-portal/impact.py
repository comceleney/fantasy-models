"""Box-score impact rating (points per 100 possessions vs an average D-I player), fit to team results.

Team adjusted offense (defense) above average = sum over players of (floor share x f(player rates)),
with conference fixed effects so the coefficients come from within-conference comparisons (same
competition level). A player's raw impact is f(his rates); the team's unexplained remainder is then
spread over his minutes, which puts every player on one national scale (BPM-style team adjustment).
"""
import numpy as np
import pandas as pd

OFF = ["usg", "ts_x_usg", "tpar", "ftr", "ast_pct", "tov_x_usg", "orb_pct"]
DEF = ["drb_pct", "stl_pct", "blk_pct", "pf40"]


SIZE_RATES = ["orb_pct", "drb_pct", "blk_pct", "ast_pct", "stl_pct", "tpar"]


def size_curves(d):
    """Expected rate given height (quadratic, minutes-weighted). Rates are graded against a player's
    size so a center gets no credit for rebounding like a typical center."""
    q = d[(d.mp >= 200) & d.ht.notna()]
    return {c: np.polyfit(q.ht, q[c].fillna(q[c].median()), 2, w=np.sqrt(q.mp)) for c in SIZE_RATES}


def features(d, means=None):
    d = d.copy()
    if means is None:
        q = d[d.mp >= 200]
        means = {c: np.average(q[c].fillna(q[c].median()), weights=q.mp) for c in
                 ["usg", "ts", "tpar", "ftr", "ast_pct", "tov_pct", "orb_pct", "drb_pct", "stl_pct", "blk_pct", "pf40", "ht"]}
        means["curves"] = size_curves(d)
    ht = d.ht.fillna(means["ht"])
    for c in SIZE_RATES:
        d[c] = d[c] - np.polyval(means["curves"][c], ht) + means[c]   # relative to size, re-centered
    f = pd.DataFrame(index=d.index)
    ts = d.ts.fillna(means["ts"])
    f["usg"] = d.usg - means["usg"]
    f["ts_x_usg"] = (ts - means["ts"]) * d.usg          # efficiency, weighted by how much he shoots
    f["tpar"] = d.tpar.fillna(means["tpar"]) - means["tpar"]
    f["ftr"] = d.ftr.fillna(means["ftr"]) - means["ftr"]
    f["ast_pct"] = d.ast_pct - means["ast_pct"]
    f["tov_x_usg"] = (d.tov_pct - means["tov_pct"]) * d.usg
    for c in ["orb_pct", "drb_pct", "stl_pct", "blk_pct", "pf40"]:
        f[c] = d[c] - means[c]
    f["ht"] = d.ht.fillna(means["ht"]) - means["ht"]
    return f, means


def fit(d, seasons, lam=1.0):
    """Returns coefficient dict for offense and defense."""
    q = d[d.season.isin(seasons)].copy()
    f, means = features(q)
    on = (q.mp / q.t_min).values
    out = {}
    for side, cols, target in (("off", OFF, "adj_o"), ("def", DEF, "adj_d")):
        X = f[cols].values * on[:, None]
        key = list(zip(q.season, q.teamId))
        g = pd.DataFrame(X, columns=cols).assign(k=key).groupby("k").sum()
        t = q.drop_duplicates(["season", "teamId"]).set_index(["season", "teamId"], drop=False)
        t.index = list(t.index)
        t = t.loc[g.index]
        lg = t.groupby("season")[target].transform("mean")
        y = (t[target] - lg) * (1 if side == "off" else -1)   # defense: points prevented
        # conference x season fixed effects (absorbed by demeaning within group)
        grp = (t.season.astype(str) + "|" + t.t_conf.astype(str)).values
        Xg = g.values - pd.DataFrame(g.values).groupby(grp).transform("mean").values
        yg = y.values - pd.Series(y.values).groupby(grp).transform("mean").values
        b = np.linalg.solve(Xg.T @ Xg + lam * np.eye(len(cols)), Xg.T @ yg)
        out[side] = dict(zip(cols, b))
    out["means"] = means
    # height bias of raw impact, measured on the fit seasons
    tmp = q.copy()
    tmp["o_raw"] = sum(f[c] * b for c, b in out["off"].items())
    tmp["d_raw"] = sum(f[c] * b for c, b in out["def"].items())
    tmp = tmp[(tmp.mp >= 200) & tmp.ht.notna()]
    out["size_bias"] = {r: np.polyfit(tmp.ht, tmp[r], 2, w=tmp.mp) for r in ("o_raw", "d_raw")}
    return out


def apply(d, coef, team_adjust=True):
    f, _ = features(d, coef["means"])
    d = d.copy()
    d["o_raw"] = sum(f[c] * b for c, b in coef["off"].items())
    d["d_raw"] = sum(f[c] * b for c, b in coef["def"].items())
    # size-neutral: remove the minutes-weighted mean raw impact at each height (smooth curve), so a
    # player is graded against players his size. Positional value is not identified by box + team data.
    ht = d.ht.fillna(coef["means"]["ht"])
    for raw in ("o_raw", "d_raw"):
        d[raw] = d[raw] - np.polyval(coef["size_bias"][raw], ht)
    if team_adjust:
        on = d.mp / d.t_min
        for side, raw, target, sgn in (("o", "o_raw", "adj_o", 1), ("d", "d_raw", "adj_d", -1)):
            lg = d.groupby("season")[target].transform("mean")
            team_y = (d[target] - lg) * sgn
            expl = (d[raw] * on).groupby([d.season, d.teamId]).transform("sum")
            tot_on = on.groupby([d.season, d.teamId]).transform("sum")
            d[side + "_imp"] = d[raw] + (team_y - expl) / tot_on
        d["impact"] = d.o_imp + d.d_imp
    d["impact_raw"] = d.o_raw + d.d_raw
    return d
