"""Build the player-season table: per-possession rates computed against team totals, level context
(adjusted team ratings, conference strength), height, experience, and season-to-season links."""
import json, os
import numpy as np
import pandas as pd

HIST = os.environ.get("CBB_HIST", "hist")
SEASONS = range(2021, 2028)


def load_season(s):
    P = pd.json_normalize(json.load(open(f"{HIST}/stats_player_season_{s}.json")), sep="_")
    T = pd.json_normalize(json.load(open(f"{HIST}/stats_team_season_{s}.json")), sep="_")
    A = pd.DataFrame(json.load(open(f"{HIST}/ratings_adjusted_{s}.json")))
    T = T.merge(A[["teamId", "offensiveRating", "defensiveRating", "netRating"]].rename(
        columns={"offensiveRating": "adj_o", "defensiveRating": "adj_d", "netRating": "adj_net"}), on="teamId", how="inner")
    t = pd.DataFrame(dict(
        teamId=T.teamId, season=s, t_min=T.totalMinutes, t_poss=T.teamStats_possessions, opp_poss=T.opponentStats_possessions,
        t_fgm=T.teamStats_fieldGoals_made, t_orb=T.teamStats_rebounds_offensive, t_drb=T.teamStats_rebounds_defensive,
        o_orb=T.opponentStats_rebounds_offensive, o_drb=T.opponentStats_rebounds_defensive,
        o_2pa=T.opponentStats_twoPointFieldGoals_attempted, t_games=T.games, t_pace=T.pace,
        adj_o=T.adj_o, adj_d=T.adj_d, adj_net=T.adj_net, t_conf=T.conference, t_wins=T.wins))
    p = pd.DataFrame(dict(
        season=s, aid=P.athleteId, name=P.name, teamId=P.teamId, team=P.team, conf=P.conference, pos=P.position,
        g=P.games, gs=P.starts, mp=P.minutes, pts=P.points, ast=P.assists, stl=P.steals, blk=P.blocks, tov=P.turnovers,
        pf=P.fouls, fga=P.fieldGoals_attempted, fgm=P.fieldGoals_made, fta=P.freeThrows_attempted,
        ftm=P.freeThrows_made, tpa=P.threePointFieldGoals_attempted, tpm=P.threePointFieldGoals_made,
        orb=P.rebounds_offensive, drb=P.rebounds_defensive, ortg_api=P.offensiveRating, drtg_api=P.defensiveRating,
        porpag=P.PORPAG))
    p = p.merge(t, on=["teamId", "season"], how="inner")   # D-I teams only (have adjusted ratings)
    return p


def rates(d):
    d = d.copy()
    mp = d.mp.clip(lower=1)
    on = mp / d.t_min                         # t_min is GAME minutes (40/game + OT): fraction of team time on floor
    d["min_pct"] = on
    d["poss_on"] = d.t_poss * on              # team offensive possessions while on court
    tsa = d.fga + 0.44 * d.fta
    d["usg"] = (tsa + d.tov) / d.poss_on.clip(lower=1)
    d["ts"] = np.where(tsa > 0, d.pts / (2 * tsa.clip(lower=1e-9)), np.nan)
    d["tpar"] = np.where(d.fga > 0, d.tpa / d.fga.clip(lower=1), np.nan)
    d["ftr"] = np.where(d.fga > 0, d.fta / d.fga.clip(lower=1), np.nan)
    d["tp_pct"] = np.where(d.tpa > 0, d.tpm / d.tpa.clip(lower=1), np.nan)
    d["ft_pct"] = np.where(d.fta > 0, d.ftm / d.fta.clip(lower=1), np.nan)
    d["ast_pct"] = d.ast / (on * d.t_fgm - d.fgm).clip(lower=1)
    d["tov_pct"] = d.tov / (tsa + d.tov).clip(lower=1)
    d["orb_pct"] = d.orb / (on * (d.t_orb + d.o_drb)).clip(lower=1)
    d["drb_pct"] = d.drb / (on * (d.t_drb + d.o_orb)).clip(lower=1)
    d["stl_pct"] = d.stl / (on * d.opp_poss).clip(lower=1)
    d["blk_pct"] = d.blk / (on * d.o_2pa).clip(lower=1)
    d["pf40"] = d.pf / mp * 40
    d["pts_poss"] = d.pts / d.poss_on.clip(lower=1)
    return d


def heights():
    rows = []
    for s in SEASONS:
        for t in json.load(open(f"{HIST}/teams_roster_{s}.json")):
            for p in t["players"]:
                if p.get("height"):
                    rows.append((p["id"], s, p["height"], p.get("weight"), p.get("startSeason")))
    h = pd.DataFrame(rows, columns=["aid", "season", "ht", "wt", "start"])
    return h.sort_values("season").groupby("aid").agg(ht=("ht", "last"), wt=("wt", "last"))


def build():
    d = pd.concat([load_season(s) for s in SEASONS], ignore_index=True)
    d = rates(d)
    d = d.merge(heights(), left_on="aid", right_index=True, how="left")
    # conference strength: minutes-weighted mean adjusted net rating of the conference's teams
    cs = d.drop_duplicates(["season", "teamId"]).groupby(["season", "t_conf"]).adj_net.mean().rename("conf_net")
    d = d.join(cs, on=["season", "t_conf"])
    # experience: number of prior D-I seasons on record (2021 is the first year we have, so it understates)
    d = d.sort_values(["aid", "season"])
    d["exp"] = d.groupby("aid").cumcount()
    # multiple teams in one season (rare): keep the larger-minutes stint
    d = d.sort_values("mp").drop_duplicates(["aid", "season"], keep="last")
    return d


if __name__ == "__main__":
    d = build()
    d.to_pickle("ps.pkl")
    print(d.shape, d.season.value_counts().sort_index().to_dict())
    print("height coverage (mp>=200):", d[d.mp >= 200].ht.notna().mean().round(3))
    q = d[d.mp >= 300]
    print(q[["usg", "ts", "ast_pct", "tov_pct", "orb_pct", "drb_pct", "stl_pct", "blk_pct", "min_pct"]].describe().round(3).T[["mean", "50%", "max"]])
