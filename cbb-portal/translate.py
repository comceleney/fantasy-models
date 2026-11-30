"""Transfer translation: predict a player's next-season rates, box impact and role at a destination,
from his current season and the level change. Trained on every consecutive-season pair (returners
and transfers) with a transfer flag; graded on held-out transfer classes.

Level inputs use only what a coach knows at portal time: the player's current team and conference
ratings, and the destination team's CURRENT-season rating and conference.
"""
import numpy as np
import pandas as pd

RATES = ["usg", "ts", "tpar", "ftr", "ast_pct", "tov_pct", "orb_pct", "drb_pct", "stl_pct", "blk_pct", "tp_pct"]
TARGETS = RATES + ["o_raw", "d_raw", "min_pct"]
LAM = 5.0


def pairs(x, min_mp=200):
    """Season s row joined to the same player's season s+1 row."""
    x = x.sort_values(["aid", "season"])
    nx = x.groupby("aid").shift(-1)
    p = x.copy()
    for c in TARGETS + ["teamId", "season", "mp", "t_conf", "team"]:
        p["n_" + c] = nx[c]
    p = p[(p.n_season == p.season + 1) & (p.mp >= min_mp)]
    p["transfer"] = (p.n_teamId != p.teamId).astype(float)
    return p


def dest_context(p, x):
    """Destination team's rating and conference strength in season s (known at portal time)."""
    t = x.drop_duplicates(["season", "teamId"])[["season", "teamId", "adj_net", "conf_net"]]
    t = t.rename(columns={"teamId": "n_teamId", "adj_net": "dest_net", "conf_net": "dest_conf"})
    p = p.merge(t, on=["season", "n_teamId"], how="left")
    # destination new to D-I or missing: fall back to its next-season conference mean
    return p


def design(p, target):
    """Feature matrix for one target."""
    lm = np.log(p.mp.clip(lower=50)) - np.log(600)
    f = pd.DataFrame(index=p.index)
    y0 = p[target].fillna(p[target].median())
    f["y0"] = y0
    f["y0_x_lm"] = y0 * lm                       # more minutes -> trust last season more
    f["lm"] = lm
    f["d_conf"] = (p.dest_conf - p.conf_net) / 10       # competition change (per 10 pts of net rating)
    f["d_team"] = (p.dest_net - p.adj_net) / 10          # teammate quality change
    f["y0_x_dconf"] = y0 * f.d_conf
    f["transfer"] = p.transfer
    # moving up and moving down are not symmetric (players who step up were chosen by better staffs)
    f["up"] = p.transfer * f.d_conf.clip(lower=0)
    f["down"] = p.transfer * f.d_conf.clip(upper=0)
    f["y0_x_transfer"] = y0 * p.transfer
    f["exp"] = p.exp.clip(upper=4)
    f["min_pct"] = p.min_pct
    f["usg"] = p.usg
    f["o_raw"] = p.o_raw
    f["d_raw"] = p.d_raw
    f["ht"] = (p.ht.fillna(77) - 77) / 3
    f["const"] = 1.0
    return f


def fit_one(p, target):
    m = p["n_" + target].notna() & p.dest_conf.notna() & (p.n_mp >= (1 if target == "min_pct" else 200))
    q = p[m]
    X = design(q, target)
    y = q["n_" + target].values
    w = np.sqrt(q.n_mp.clip(lower=1).values) if target != "min_pct" else np.ones(len(q))
    Xm = X.values
    pen = np.full(Xm.shape[1], LAM); pen[-1] = 0
    W = w[:, None]
    b = np.linalg.solve((Xm * W).T @ Xm + np.diag(pen), (Xm * W).T @ y)
    return dict(cols=list(X.columns), b=b)


def fit(p):
    return {t: fit_one(p, t) for t in TARGETS}


def predict(model, p):
    out = pd.DataFrame(index=p.index)
    for t, m in model.items():
        X = design(p, t)[m["cols"]].values
        out["p_" + t] = X @ m["b"]
    out["p_impact_raw"] = out.p_o_raw + out.p_d_raw
    return out
