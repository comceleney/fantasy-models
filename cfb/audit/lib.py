"""Shared pieces for the audit: the current model replicated on the archive frame,
the evaluation population, and inference that respects the clustering."""
import numpy as np
import pandas as pd

PRI = dict(ypc=200., ypa=300., ypr=40., tdru=300., tdrc=100., tdpa=500., intr=500.)
SC = dict(pass_yd=.04, pass_td=4., ints=-2., rush_yd=.1, rush_td=6., rec_yd=.1, rec_td=6.)
POS = ('QB', 'RB', 'WR', 'TE')
TOPN = {'QB': 50, 'RB': 70, 'WR': 100, 'TE': 40}


def load():
    g = pd.read_parquet('data/archive/frame.parquet')
    g = g[g.pos.isin(POS)].copy()
    return g


def league_rates(g):
    """Position rates pooled over all EARLIER seasons, so no season sees itself."""
    out = {}
    for s in sorted(g.season.unique()):
        p = g[g.season < s] if s > g.season.min() else g[g.season == s]
        r = p.groupby('pos')[['rush_yd', 'rush_att', 'rush_td', 'pass_yd', 'pass_att',
                              'pass_td', 'ints', 'rec_yd', 'rec', 'rec_td']].sum()
        out[s] = pd.DataFrame(dict(
            ypc=r.rush_yd / r.rush_att, tdru=r.rush_td / r.rush_att,
            ypa=r.pass_yd / r.pass_att.clip(lower=1), tdpa=r.pass_td / r.pass_att.clip(lower=1),
            intr=r.ints / r.pass_att.clip(lower=1),
            ypr=r.rec_yd / r.rec.clip(lower=1), tdrc=r.rec_td / r.rec.clip(lower=1)))
    return out


def add_rates(g, pri=PRI):
    lr = league_rates(g)
    L = pd.concat({s: v for s, v in lr.items()}, names=['season', 'pos']).reset_index()
    L = L.rename(columns={c: 'lg_' + c for c in PRI})
    g = g.merge(L, on=['season', 'pos'], how='left')
    def sh(num, den, key):
        return (g[num] + pri[key] * g['lg_' + key]) / (g[den] + pri[key])
    g['r_ypc'] = sh('rush_yd_b', 'rush_att_b', 'ypc')
    g['r_tdru'] = sh('rush_td_b', 'rush_att_b', 'tdru')
    g['r_ypa'] = sh('pass_yd_b', 'pass_att_b', 'ypa')
    g['r_tdpa'] = sh('pass_td_b', 'pass_att_b', 'tdpa')
    g['r_intr'] = sh('ints_b', 'pass_att_b', 'intr')
    g['r_ypr'] = sh('rec_yd_b', 'rec_b', 'ypr')
    g['r_tdrc'] = sh('rec_td_b', 'rec_b', 'tdrc')
    g['v_pass'] = g.r_ypa * .04 + g.r_tdpa * 4 - g.r_intr * 2     # points per attempt
    g['v_rush'] = g.r_ypc * .1 + g.r_tdru * 6
    g['v_rec'] = g.r_ypr * .1 + g.r_tdrc * 6
    return g


def base_from(g, pa, ru, rc):
    return pa * g.v_pass + ru * g.v_rush + rc * g.v_rec


def m0(g):
    """The current production logic, component by component."""
    gp = g.gp_b.clip(lower=1)
    pa = .7 * g.pass_att_b / gp + .3 * g.pass_att_l3.fillna(g.pass_att_b / gp)
    ru = .7 * g.rush_att_b / gp + .3 * g.rush_att_l3.fillna(g.rush_att_b / gp)
    rc = g.rec_b / gp
    share = np.where(g.team_db_b > 0, g.db_b / g.team_db_b.clip(lower=1), 0.0)
    vb = np.where((g.pos == 'QB') & (share >= .70),
                  np.clip(.885 / np.maximum(share, .01), 1.0, 1.25), 1.0)
    g['m0_nobump'] = base_from(g, pa, ru, rc)
    g['m0_base'] = base_from(g, pa * vb, np.where(g.pos == 'QB', ru * vb, ru), rc)
    # defence, the published form: shrink by n/(n+9), then rescale to unit SD
    g['shrunk'] = g.raw * g.n / (g.n + 9.0)
    fb = g[g.opp_div == 'fbs'].drop_duplicates(['season', 'week', 'opp'])
    sd = fb.groupby(['season', 'week']).shrunk.std(ddof=0).rename('sd_shr')
    g = g.merge(sd, on=['season', 'week'], how='left')
    g['dsd'] = (g.shrunk / g.sd_shr).fillna(0.0)
    g['m0_def'] = g.m0_base * (1 + .106 * g.dsd)
    # market, the reconstructed form
    z = g.groupby(['season', 'week']).implied.transform(lambda x: (x - x.mean()) / x.std(ddof=0))
    g['imp_z'] = z
    g['m0'] = g.m0_def * (1 + (0.4 * z.fillna(0.0)).clip(-.25, .25))
    g['b_fpg'] = g.FP_b / gp
    g['b_l3'] = g.fp_l3
    return g


def population(g, min_gp=1):
    """Who the model is for: FBS players the format would roster, chosen on prior
    information only so the selection cannot see the outcome."""
    e = g[(g['div'] == 'fbs') & (g.season >= 2015) & (g.gp_b >= min_gp) & (g.week >= 2)].copy()
    e['prior_rank'] = e.groupby(['season', 'week', 'pos']).b_fpg.rank(ascending=False, method='first')
    e = e[e.prior_rank <= e.pos.map(TOPN)]
    e['cl'] = e.season * 100 + e.week
    return e


def score(e, col):
    x = e[col] - e.FP
    return dict(mae=float(x.abs().mean()), rmse=float(np.sqrt((x ** 2).mean())),
                corr=float(np.corrcoef(e[col], e.FP)[0, 1]), bias=float(-x.mean()))


def paired(e, a, b, B=2000, seed=7, metric='mae'):
    """Difference in error, a minus b, with a week-clustered bootstrap interval."""
    f = (lambda x: x.abs()) if metric == 'mae' else (lambda x: x ** 2)
    d = f(e[a] - e.FP) - f(e[b] - e.FP)
    cl = pd.DataFrame({'d': d.values, 'cl': e.cl.values}).groupby('cl').d.agg(['sum', 'size'])
    rng = np.random.default_rng(seed)
    s, n = cl['sum'].values, cl['size'].values
    idx = rng.integers(0, len(cl), (B, len(cl)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    est = s.sum() / n.sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(diff=float(est), lo=float(lo), hi=float(hi),
                naive_se=float(d.std(ddof=1) / np.sqrt(len(d))),
                cluster_se=float(boot.std(ddof=1)), clusters=int(len(cl)))
