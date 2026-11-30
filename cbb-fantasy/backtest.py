"""Walk-forward backtest: for each date d, fit everything on games before d, project games on d."""
import copy
import numpy as np
import pandas as pd
import model as M

L = pd.read_pickle("L.pkl")
T = pd.read_pickle("T.pkl")
OD = M.offdef_table(T)
DATES = sorted(L.date.unique())
TUNE = [d for d in DATES if pd.Timestamp("2026-11-08") <= d <= pd.Timestamp("2026-11-14")]
TEST = [d for d in DATES if pd.Timestamp("2026-11-15") <= d]
_rcache = {}
_acache = {}


def avail_table(d):
    if d not in _acache:
        H = L[(L.date < d)]
        _acache[d] = M.fit_avail(H[H["min"] > 0])
    return _acache[d]


def ratings(d, P):
    key = (d, tuple(sorted(P["lam"].items())), P["lam_home"], P["period_days"], P["lam_period"])
    if key not in _rcache:
        _rcache[key] = M.fit_ratings(OD, P, d)
    return _rcache[key]


def run(P, dates, actual_minutes=False, normalize=None):
    out = []
    for d in dates:
        R = ratings(d, P)
        H = L[(L.date < d)]
        H = H[H["min"] > 0]
        st = M.player_state(H, R, P)
        tg = L[(L.date == d) & (L["min"] > 0) & L.aid.isin(st.index)].copy()
        e = M.project_games(st, tg[["aid", "teamId", "oppId", "home", "neutral"]], R, P)
        if normalize is not None:
            # every player with history for the teams playing today (no knowledge of who played)
            f = M.avail_features(H)
            day = L[L.date == d].drop_duplicates(["gameId", "teamId"])[["gameId", "teamId", "oppId", "home", "neutral", "gmin"]]
            f = f.merge(day, on="teamId")
            f = f[f.aid.isin(st.index)]
            f["p_play"] = M.predict_avail(f, avail_table(d))
            ef = M.project_games(st, f[["aid", "teamId", "oppId", "home", "neutral"]].reset_index(drop=True), R, P)
            f["pm"] = ef.p_min.values
            tot = f.assign(x=f.p_play * f.pm).groupby(["gameId", "teamId"]).x.sum()
            fac = (P.get("team_minutes", 200.0) / tot) ** normalize
            k = list(zip(tg.gameId, tg.teamId))
            scale = np.array([fac.get(kk, 1.0) for kk in k])
            for c in e.columns:
                e[c] = e[c] * scale
        if actual_minutes:  # isolate the rate model
            scale = tg["min"].values / np.maximum(e.p_min.values, 1e-6)
            for c in e.columns:
                if c != "p_min":
                    e[c] = e[c] * scale
            e["p_min"] = tg["min"].values
        r = pd.concat([tg.reset_index(drop=True), e.reset_index(drop=True)], axis=1)
        # season-average baseline (what a raw FP/G ranking implies)
        sa = H.groupby("aid").fp.mean()
        r["base_avg"] = r.aid.map(sa).values
        r["n_prior"] = r.aid.map(st.n).values
        r["d"] = d
        out.append(r)
    return pd.concat(out, ignore_index=True)


def score(r, col="p_fp"):
    e = r[col] - r.fp
    return dict(mae=np.abs(e).mean(), rmse=np.sqrt((e ** 2).mean()), bias=e.mean(), n=len(r))
