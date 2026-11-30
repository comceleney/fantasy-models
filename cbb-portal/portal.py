"""
Portal evaluation tools (no fantasy scoring anywhere).

  python3 -I portal.py board  <dest team> [base season] [--max-conf-net N]   candidate board translated to a destination
  python3 -I portal.py needs  <team> [season] [--departing "Name;Name"]       what a program is losing, by size band
  python3 -I portal.py player "<name>" <dest team> [base season]             one-page writeup (markdown) + email draft

Impact = box-score points per 100 possessions vs an average D-I player of the same size (see METHOD.md).
"""
import os, pickle, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import impact as I
import translate as Tr

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW = ["usg", "ts", "tp_pct", "tpar", "ast_pct", "tov_pct", "orb_pct", "drb_pct", "stl_pct", "blk_pct"]
LABEL = dict(usg="Usage", ts="True shooting", tp_pct="3P%", tpar="3PA rate", ast_pct="Assist rate", tov_pct="Turnover rate",
             orb_pct="Off. reb. rate", drb_pct="Def. reb. rate", stl_pct="Steal rate", blk_pct="Block rate")


def load():
    x = pd.read_pickle(os.path.join(HERE, "psi.pkl"))
    mpath = os.path.join(HERE, "translate_model.pkl")
    if os.path.exists(mpath):
        M = pickle.load(open(mpath, "rb"))
    else:
        p = Tr.dest_context(Tr.pairs(x), x)
        M = Tr.fit(p)
        pickle.dump(M, open(mpath, "wb"))
    return x, M


def size_band(ht):
    return pd.cut(ht, [0, 75.5, 79.5, 99], labels=["guard (6'3\" and under)", "wing (6'4\"-6'7\")", "big (6'8\" and up)"])


def team_row(x, team, season):
    t = x[(x.season == season) & (x.team.str.lower() == team.lower())]
    if t.empty:
        raise SystemExit(f"No D-I team '{team}' in {season}. Check spelling (e.g. 'Saint Mary's', 'UConn').")
    return t.iloc[0]


def translate_to(x, M, rows, dest_team, base_season):
    """Translate players' base-season rows to a destination team (its base-season rating/conference)."""
    d = team_row(x, dest_team, base_season)
    p = rows.copy()
    p["n_teamId"] = d.teamId
    p["dest_net"] = d.adj_net
    p["dest_conf"] = d.conf_net
    p["transfer"] = (p.teamId != d.teamId).astype(float)
    pr = Tr.predict(M, p)
    return p.join(pr), d


POS = {"G": "guard", "F": "forward", "C": "center"}


def pos_word(p):
    return POS.get(str(p or "").strip()[:1].upper(), "player")


def ftin(h):
    return "" if pd.isna(h) else f"{int(h) // 12}'{int(h) % 12}\""


# ------------------------------------------------------------------ board
def board(dest_team, base_season=2026, max_conf_net=None, min_mp=400):
    x, M = load()
    current = set(x[x.season == base_season + 1].aid)          # still playing college ball now
    c = x[(x.season == base_season) & (x.mp >= min_mp) & x.aid.isin(current)].copy()
    if max_conf_net is not None:
        c = c[c.conf_net <= max_conf_net]
    p, d = translate_to(x, M, c, dest_team, base_season)
    p = p[p.teamId != d.teamId]
    # compare to the destination conference's rotation players this base season
    conf = x[(x.season == base_season) & (x.t_conf == d.t_conf) & (x.min_pct >= 0.4)]
    p["pctile_in_dest_conf"] = p.p_impact_raw.apply(lambda v: (conf.impact_raw < v).mean() * 100)
    now = x[x.season == base_season + 1].set_index("aid")
    p["now_team"] = p.aid.map(now.team)
    p["now_mp"] = p.aid.map(now.mp)
    p["now_impact"] = p.aid.map(now.impact_raw)
    p["size"] = size_band(p.ht)
    out = p.sort_values("p_impact_raw", ascending=False)[[
        "name", "team", "t_conf", "now_team", "size", "ht", "exp", "mp", "min_pct", "impact_raw", "impact",
        "p_impact_raw", "p_o_raw", "p_d_raw", "p_min_pct", "pctile_in_dest_conf",
        "usg", "p_usg", "ts", "p_ts", "tp_pct", "p_tp_pct", "ast_pct", "p_ast_pct", "tov_pct", "p_tov_pct",
        "drb_pct", "p_drb_pct", "orb_pct", "p_orb_pct", "blk_pct", "p_blk_pct", "stl_pct", "p_stl_pct",
        "now_mp", "now_impact"]]
    out = out.rename(columns={"team": f"team_{base_season}", "t_conf": "conf", "impact_raw": "box_impact",
                              "impact": "national_impact", "p_impact_raw": "proj_impact_at_dest", "p_o_raw": "proj_off",
                              "p_d_raw": "proj_def", "p_min_pct": "proj_min_share", "exp": "seasons_on_record"})
    return out, d


# ------------------------------------------------------------------ needs
def needs(team, season=2026, departing=None):
    x, _ = load()
    t = x[(x.season == season) & (x.team.str.lower() == team.lower())].copy()
    if t.empty:
        raise SystemExit(f"No team '{team}' in {season}")
    nxt = set(x[x.season == season + 1].aid)
    if departing:
        gone = t.name.isin(departing)
    else:   # default: anyone not on a D-I roster's stat sheet the next season (only works looking back)
        gone = ~t.aid.isin(nxt) if season + 1 in set(x.season) else t.exp >= 4
    t["leaving"] = gone
    t["size"] = size_band(t.ht)
    t["poss_share"] = t.min_pct / 5
    by = t.groupby(["size", "leaving"], observed=True).agg(minutes=("mp", "sum"), impact_x_min=("impact_raw", lambda s: (s * t.loc[s.index, "min_pct"]).sum())).reset_index()
    tm = t.iloc[0]
    conf = x[(x.season == season) & (x.t_conf == tm.t_conf)].drop_duplicates("teamId")
    # team rate profile vs conference (what the roster does well/poorly)
    agg = {}
    for c in ["ts", "tov_pct", "orb_pct", "drb_pct", "blk_pct", "tpar", "tp_pct", "stl_pct"]:
        def team_rate(df):
            return np.average(df[c].fillna(df[c].median()), weights=df.mp)
        vals = x[(x.season == season) & (x.t_conf == tm.t_conf)].groupby("teamId").apply(team_rate)
        mine = team_rate(t)
        agg[c] = (mine, int((vals > mine).sum()) + 1, len(vals))
    return t, by, agg, tm


def needs_report(team, season=2026, departing=None):
    t, by, agg, tm = needs(team, season, departing)
    tot = t.mp.sum()
    ss = f"{season - 1}-{str(season)[2:]}"
    L = [f"# {tm.team} needs ({ss} roster, {tm.t_conf})", "",
         "Departing players: " + (", ".join(f"{r['name']} ({ftin(r.ht)}, {r.mp:.0f} min, box impact {r.impact_raw:+.1f})"
                                           for _, r in t[t.leaving].sort_values("mp", ascending=False).iterrows()) or "none listed"), "",
         "| Size band | Minutes leaving | Share of team minutes | Avg box impact of departing minutes |", "|---|---|---|---|"]
    for band, g in t[t.leaving].groupby("size", observed=True):
        L.append(f"| {band} | {g.mp.sum():.0f} | {g.mp.sum() / tot:.0%} | {np.average(g.impact_raw, weights=g.mp):+.1f} |")
    L += ["", "Team profile vs conference (1 = best):", ""]
    better_low = {"tov_pct"}
    for c, (v, rk, n) in agg.items():
        if c in better_low:
            rk = n - rk + 1
        L.append(f"- {LABEL.get(c, c)}: {v:.1%} ({rk} of {n})")
    return "\n".join(L)


# ------------------------------------------------------------------ comps + one-pager
def comps(x, M, row, dest, k=8):
    """Past transfers with similar profiles who made a similar move; returns their actual next season."""
    p = Tr.dest_context(Tr.pairs(x), x)
    h = p[(p.transfer == 1) & p.dest_conf.notna() & (p.n_mp >= 150)].copy()
    feats = ["usg", "ts", "ast_pct", "tov_pct", "orb_pct", "drb_pct", "blk_pct", "stl_pct", "tpar", "ht", "min_pct"]
    Z = h[feats].fillna(h[feats].median())
    mu, sd = Z.mean(), Z.std()
    z = ((Z - mu) / sd).values
    r = ((row[feats].astype(float).fillna(mu) - mu) / sd).values
    jump = (dest.conf_net - row.conf_net) / 4
    hj = ((h.dest_conf - h.conf_net) / 4).values
    dist = np.sqrt(((z - r) ** 2).sum(1) + 2 * (hj - jump) ** 2 + 0.5 * (((h.conf_net.values - row.conf_net) / 4) ** 2))
    h["dist"] = dist
    h = h[h.aid != row.aid].nsmallest(k, "dist")
    h["n_impact_raw"] = h.n_o_raw + h.n_d_raw
    return h[["name", "team", "season", "n_team", "impact_raw", "n_impact_raw", "min_pct", "n_min_pct", "ts", "n_ts", "usg", "n_usg"]]


def player(name, dest_team, base_season=2026):
    x, M = load()
    r = x[(x.season == base_season) & (x.name.str.lower() == name.lower())]
    if r.empty:
        raise SystemExit(f"No '{name}' in {base_season}")
    r = r.sort_values("mp").tail(1)
    p, d = translate_to(x, M, r, dest_team, base_season)
    row = p.iloc[0]
    hist = x[x.aid == row.aid].sort_values("season")
    now = x[(x.aid == row.aid) & (x.season == base_season + 1)]
    cp = comps(x, M, row, d)
    conf = x[(x.season == base_season) & (x.t_conf == d.t_conf) & (x.min_pct >= 0.4)]
    pct = (conf.impact_raw < row.p_impact_raw).mean() * 100
    ss = f"{base_season - 1}-{str(base_season)[2:]}"
    L = []
    L.append(f"# {row['name']}: projected at {d.team}")
    L.append("")
    L.append(f"{ftin(row.ht)} {pos_word(row.pos)}, {row.team} ({row.t_conf}). {ss}: {int(row.g)} games, {row.min_pct:.0%} of team minutes, {int(row.mp)} minutes.")
    if len(now):
        n0 = now.iloc[0]
        L.append(f"This season so far: {n0.team}, {int(n0.g)} games, {int(n0.mp)} minutes, box impact {n0.impact_raw:+.1f}.")
    L.append("")
    L.append(f"**Projection at {d.team} ({d.t_conf}):** box impact {row.p_impact_raw:+.1f} per 100 possessions "
             f"(offense {row.p_o_raw:+.1f}, defense {row.p_d_raw:+.1f}), which would rank in the {pct:.0f}th percentile of "
             f"{d.t_conf} rotation players in {ss}. Projected role: about {max(row.p_min_pct, 0):.0%} of minutes.")
    L.append("")
    L.append(f"Level change: {row.t_conf} average team rating {row.conf_net:+.1f} to {d.t_conf} {d.conf_net:+.1f} "
             f"({d.conf_net - row.conf_net:+.1f}).")
    L.append("")
    L.append(f"| | {ss} at {row.team} | Projected at {d.team} |")
    L.append("|---|---|---|")
    for c in SHOW:
        a, b = row[c], row.get("p_" + c, np.nan)
        L.append(f"| {LABEL[c]} | {a:.1%} | {b:.1%} |" if pd.notna(a) else f"| {LABEL[c]} | n/a | {b:.1%} |")
    L.append(f"| Box impact (per 100, size-neutral) | {row.impact_raw:+.1f} | {row.p_impact_raw:+.1f} |")
    L.append("")
    L.append("**Career:**")
    L.append("")
    L.append("| Season | Team | Minutes | Min share | Usage | TS | Box impact |")
    L.append("|---|---|---|---|---|---|---|")
    for _, hrow in hist.iterrows():
        small = hrow.mp < 150
        L.append(f"| {hrow.season - 1}-{str(hrow.season)[2:]} | {hrow.team} | {int(hrow.mp)} | {hrow.min_pct:.0%} | "
                 + ("small sample | | |" if small else f"{hrow.usg:.1%} | {hrow.ts:.1%} | {hrow.impact_raw:+.1f} |"))
    L.append("")
    L.append(f"**Most similar past transfers who made a similar move** (what actually happened the next season): "
             f"average box impact {cp.impact_raw.mean():+.1f} before, {cp.n_impact_raw.mean():+.1f} after; "
             f"minutes share {cp.min_pct.mean():.0%} before, {cp.n_min_pct.mean():.0%} after.")
    L.append("")
    L.append("| Player | Move | Impact before | Impact after | Min share after |")
    L.append("|---|---|---|---|---|")
    for _, c in cp.iterrows():
        L.append(f"| {c['name']} | {c.team} to {c.n_team} ({c.season - 1}-{str(c.season)[2:]}) | {c.impact_raw:+.1f} | {c.n_impact_raw:+.1f} | {c.n_min_pct:.0%} |")
    L.append("")
    L.append("Box impact: points per 100 possessions above an average D-I player of the same height, from a box-score model "
             "fit to opponent-adjusted team results. Projections from a translation model trained on every D-I transfer since 2021 "
             "and graded on held-out transfer classes.")
    md = "\n".join(l for l in L if l is not None)
    # email draft: one player, their need, three or four numbers, link
    top = sorted(((abs(row["p_" + c] - conf[c].mean()) / max(conf[c].std(), 1e-9), c) for c in
                  ["ts", "drb_pct", "orb_pct", "blk_pct", "ast_pct", "stl_pct", "tp_pct"] if pd.notna(row.get("p_" + c))
                  and row["p_" + c] > conf[c].mean()), reverse=True)[:2]
    WORD = dict(ts="true shooting", drb_pct="defensive rebound rate", orb_pct="offensive rebound rate", blk_pct="block rate",
                ast_pct="assist rate", stl_pct="steal rate", tp_pct="3-point shooting")
    strengths = " and ".join(f"{row['p_' + c]:.1%} {WORD[c]}" for _, c in top)
    email = (f"Subject: {row['name']} ({row.team}) for {d.team}\n\n"
             f"Coach,\n\n[One line on the minutes or role {d.team} is losing.]\n\n"
             f"{row['name']} is a {ftin(row.ht)} {pos_word(row.pos)} at {row.team}. My translation model projects his production "
             f"to hold up at your level: {row.p_impact_raw:+.1f} box impact per 100 possessions against {d.t_conf} competition, "
             f"which would be {pct:.0f}th percentile among {d.t_conf} rotation players, with a projected {strengths}.\n\n"
             f"One-page breakdown, including how comparable transfers fared after the same jump: [LINK]\n\n"
             f"[Your name]")
    return md, email


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0]
    if cmd == "board":
        mc = float(a[a.index("--max-conf-net") + 1]) if "--max-conf-net" in a else None
        pos = [v for i, v in enumerate(a[1:], 1) if not v.startswith("--") and a[i - 1] != "--max-conf-net"]
        b, d = board(pos[0], int(pos[1]) if len(pos) > 1 else 2026, mc)
        f = f"board_{d.team.replace(' ', '_')}_{pos[1] if len(pos) > 1 else 2026}.csv"
        b.to_csv(f, index=False, float_format="%.3f")
        print(f, len(b))
    elif cmd == "needs":
        dep = a[a.index("--departing") + 1].split(";") if "--departing" in a else None
        season = int(a[2]) if len(a) > 2 and not a[2].startswith("--") else 2026
        print(needs_report(a[1], season, dep))
    elif cmd == "player":
        md, email = player(a[1], a[2], int(a[3]) if len(a) > 3 else 2026)
        print(md); print("\n---\n"); print(email)
