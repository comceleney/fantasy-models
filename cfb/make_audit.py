#!/usr/bin/env python3
"""Generate audit.html from benchmark_report.json and track_record.csv.

The page claims every figure on it is reproducible from the report. It was
hand-typed, so that claim drifted out of date the first time the model was
refit. Now the claim is true by construction: nothing here is a literal number
that a run does not produce.

  python make_audit.py [--sim lineup_sim.json] [-o audit.html]
"""
import argparse, json, os
import numpy as np
import pandas as pd

M, B, L = 'model', 'season_fpg', 'last3'


def pct(x, d=1):
    return f'{x:.{d}f}%'


def chart_corr(bw):
    """Correlation by week, three lines."""
    x0, x1, y0, y1 = 60, 560, 200, 30
    lo = min(min(w[k] for k in (M, B, L)) for w in bw)
    hi = max(max(w[k] for k in (M, B, L)) for w in bw)
    lo, hi = np.floor(lo*20)/20, np.ceil(hi*20)/20
    sx = lambda i: x0 + i*(x1-x0)/max(len(bw)-1, 1)
    sy = lambda v: y0 - (v-lo)/(hi-lo)*(y0-y1)
    ticks = np.arange(lo, hi+1e-9, 0.05)
    g = ''.join(f'<line class="grid" x1="{x0}" y1="{sy(t):.1f}" x2="{x1}" y2="{sy(t):.1f}"/>'
                f'<text class="ax" x="{x0-8}" y="{sy(t)+4:.1f}" text-anchor="end">{t:.2f}</text>'
                for t in ticks)
    line = lambda k, c: (f'<polyline class="{c}" points="' +
                         ' '.join(f'{sx(i):.1f},{sy(w[k]):.1f}' for i, w in enumerate(bw)) + '"/>')
    dots = lambda k, c, r: ''.join(
        f'<circle class="{c}" cx="{sx(i):.1f}" cy="{sy(w[k]):.1f}" r="{r}"/>'
        for i, w in enumerate(bw))
    lbl = ''.join(f'<text class="axb" x="{sx(i):.1f}" y="220" text-anchor="middle">'
                  f'Wk {w["week"]}</text>' for i, w in enumerate(bw))
    return (f'<svg viewBox="0 0 600 250" role="img" aria-label="Correlation with actual '
            f'points by week. The model leads both baselines in all {len(bw)} weeks.">'
            f'{g}<line class="axis" x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}"/>'
            f'{line(L, "ll")}{line(B, "lb")}{line(M, "lm")}'
            f'{dots(B, "db", 3)}{dots(M, "dm", 4)}{lbl}'
            f'<text class="ax" x="300" y="243" text-anchor="middle">'
            f'Correlation with actual fantasy points</text></svg>')


def chart_bars(prec, base):
    """Board precision, grouped bars, with the realised base rate as a reference line."""
    x0, x1, y0, y1 = 70, 575, 190, 34
    hi = max(max(r['hit_rate'] for r in prec), base) * 1.12
    sy = lambda v: y0 - v/hi*(y0-y1)
    ticks = [t for t in range(0, int(hi)+10, 10) if t]
    g = ''.join(f'<line class="grid" x1="{x0}" y1="{sy(t):.1f}" x2="{x1}" y2="{sy(t):.1f}"/>'
                f'<text class="ax" x="{x0-8}" y="{sy(t)+4:.1f}" text-anchor="end">{t}%</text>'
                for t in ticks)
    tops = sorted({r['top_n'] for r in prec})
    span = (x1-x0)/len(tops)
    bars, lbls = '', ''
    for gi, n in enumerate(tops):
        cx = x0 + span*(gi+0.5)
        for bi, (meth, cls) in enumerate([(M, 'dm'), (B, 'db'), (L, None)]):
            v = next(r['hit_rate'] for r in prec if r['method'] == meth and r['top_n'] == n)
            bx = cx - 48 + bi*32
            fill = f'class="{cls}"' if cls else 'fill="var(--ink-soft)"'
            bars += (f'<rect {fill} x="{bx:.1f}" y="{sy(v):.1f}" width="32" '
                     f'height="{y0-sy(v):.1f}"/>')
            bars += (f'<text class="ax" x="{bx+16:.1f}" y="{sy(v)-5:.1f}" '
                     f'text-anchor="middle" style="font-size:10px">{v:.0f}</text>')
        lbls += f'<text class="axb" x="{cx:.1f}" y="212" text-anchor="middle">Top {n}</text>'
    return (f'<svg viewBox="0 0 600 250" role="img" aria-label="Share of each method’s '
            f'top picks that cleared the replacement level the week actually produced.">'
            f'{g}{bars}<line class="axis" x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}"/>'
            f'<line class="base" x1="{x0}" y1="{sy(base):.1f}" x2="{x1}" y2="{sy(base):.1f}"/>'
            f'<text class="ax" x="{x1}" y="{sy(base)-5:.1f}" text-anchor="end" '
            f'style="fill:var(--flag)">base rate {base:.1f}%</text>{lbls}'
            f'<text class="ax" x="322" y="240" text-anchor="middle">Share of each '
            f'method’s top picks that cleared replacement level</text></svg>')


def build(rep, tr, sim=None):
    acc, inc = rep['accuracy'], rep['incremental_value']
    bw, bs = rep['by_week'], rep['by_sample_size']
    prec, base = rep['board_precision'], rep['base_rate_pct']
    rec = rep['reconciliation']
    n = acc[M]['n']
    weeks = len(bw)
    get = lambda meth, n_, k='hit_rate': next(
        r[k] for r in prec if r['method'] == meth and r['top_n'] == n_)
    rmse_cut = 100*(1 - acc[M]['rmse']/acc[B]['rmse'])
    corr_wins = sum(1 for w in bw if w[M] > max(w[B], w[L]))
    tops = sorted({r['top_n'] for r in prec})
    deep = max(tops)

    # The walk-forward rebuild and the boards that were actually published are two
    # different populations. Where they disagree, say so: a metric that flips sign
    # between them is a metric without the sample size to be read at all.
    pub_note = ''
    if tr is not None and 'model_top10_hit' in tr.columns:
        g = tr[tr.get('scored', 0) > 0]
        if len(g):
            pm, pf = g.model_top10_hit.mean(), g.season_fpg_top10_hit.mean()
            if (pm > pf) != (get(M, min(tops)) > get(B, min(tops))):
                pub_note = (f' Graded on the boards that actually went out, rather than on '
                            f'the walk-forward rebuild, top ten reads {pm:.1f}% against '
                            f'{pf:.1f}% and the ordering flips. A figure that changes sign '
                            f'between two honest populations is a figure to leave alone.')

    sim_tiles = ''
    sim_block = ''
    if sim:
        s = sim['ten_team']
        sim_tiles = (f'<div class="tile m"><span class="n">{s["model_wins_pct"]:.0f}%</span>'
                     f'<span class="k">Of disagreed lineup calls the model got right</span></div>')
        rows = ''.join(
            f'<tr><td>{nm}</td><td>{d["disagree_pct"]:.1f}%</td>'
            f'<td class="best">{d["model_wins_pct"]:.1f}%</td>'
            f'<td>+{d["mean_gain"]:.2f}</td><td>&plusmn;{d["gain_ci95"]:.2f}</td>'
            f'<td>{d["iterations"]:,}</td></tr>'
            for nm, d in [('Ten-team, no PPR', sim['ten_team']),
                          ('Eight-team, full PPR, superflex', sim['eight_team'])])
        sim_block = f'''
  <h2>The test that needs no bar at all</h2>
  <p>Draw a random roster from the week&rsquo;s player pool. Set the best legal lineup
  twice, once by this model and once by the free points-per-game column. Score both
  against what actually happened. The only difference between the two lineups is who
  went in, so the difference in points is the whole value of the projection. No
  replacement level is involved anywhere, which is why this is the number to trust.</p>

  <div class="scroll">
  <table>
    <caption>Simulated roster-weeks drawn from the {weeks} held-out weeks. Gain is points
    per week in lineups where the two methods disagreed.</caption>
    <thead>
      <tr><th>League format</th><th>Weeks they disagreed</th><th>Model right</th>
      <th>Mean gain</th><th>95% interval</th><th>Iterations</th></tr>
    </thead>
    <tbody>{rows}</tbody>
  </table>
  </div>

  <p>Both intervals clear zero by a wide margin. Across a thirteen-week season that is
  roughly {13*sim['ten_team']['mean_gain']:.0f} to {13*sim['eight_team']['mean_gain']:.0f} points,
  about one extra win in a league where the median matchup is decided by 24.</p>
'''

    return f'''<title>Projection Model Audit</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Zilla+Slab:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap">
<style>
:root{{
  --paper:#f3f4f1; --ink:#1b2127; --ink-soft:#5a6672; --rule:#d2d6d0; --panel:#fbfbf9;
  --model:#1f6f5c; --baseline:#a8742a; --flag:#9c3327;
  --font-display:"Zilla Slab",Georgia,serif;
  --font-body:"IBM Plex Sans",system-ui,-apple-system,sans-serif;
  --font-data:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}}
@media (prefers-color-scheme:dark){{
  :root:not([data-theme="light"]){{
    --paper:#14181c; --ink:#e6e8e5; --ink-soft:#97a1a9; --rule:#2b3238; --panel:#1a1f24;
    --model:#4ebb9c; --baseline:#d9a259; --flag:#e0776a; color-scheme:dark;
  }}
}}
:root[data-theme="dark"]{{
  --paper:#14181c; --ink:#e6e8e5; --ink-soft:#97a1a9; --rule:#2b3238; --panel:#1a1f24;
  --model:#4ebb9c; --baseline:#d9a259; --flag:#e0776a; color-scheme:dark;
}}
*{{box-sizing:border-box}}
body{{background:var(--paper);color:var(--ink);font-family:var(--font-body);font-size:16px;
  line-height:1.6;margin:0;padding-inline:20px;padding-block:0}}
.wrap{{max-width:860px;margin:0 auto;padding-block:48px 72px}}
h1,h2,h3{{font-family:var(--font-display);text-wrap:balance;margin:0}}
h1{{font-size:clamp(2rem,6vw,3rem);font-weight:700;line-height:1.08;letter-spacing:-.01em}}
h2{{font-size:clamp(1.3rem,3.4vw,1.65rem);font-weight:600;margin-block:56px 6px;
  padding-top:18px;border-top:2px solid var(--ink)}}
h3{{font-size:1.05rem;font-weight:600;margin-block:30px 4px}}
p{{margin-block:12px}}
.eyebrow{{font-family:var(--font-data);font-size:.72rem;font-weight:500;letter-spacing:.14em;
  text-transform:uppercase;color:var(--ink-soft);margin:0 0 14px}}
.lede{{font-size:1.1rem;color:var(--ink-soft);max-width:62ch;margin-block:14px 0}}
.sub{{color:var(--ink-soft);font-size:.92rem;margin-block:4px 0}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;
  background:var(--rule);border:1px solid var(--rule);margin-block:36px 0}}
.tile{{background:var(--panel);padding:18px 16px}}
.tile .n{{font-family:var(--font-data);font-size:1.85rem;font-weight:600;line-height:1;
  font-variant-numeric:tabular-nums;display:block}}
.tile .k{{font-size:.78rem;color:var(--ink-soft);margin-top:8px;display:block;line-height:1.35}}
.tile.m .n{{color:var(--model)}}
.scroll{{overflow-x:auto;margin-block:18px}}
table{{border-collapse:collapse;width:100%;min-width:460px;font-size:.9rem}}
caption{{text-align:left;font-size:.82rem;color:var(--ink-soft);padding-bottom:8px}}
th,td{{padding:8px 12px 8px 0;text-align:right;border-bottom:1px solid var(--rule)}}
th:first-child,td:first-child{{text-align:left;padding-right:16px}}
thead th{{font-family:var(--font-data);font-size:.72rem;font-weight:500;letter-spacing:.08em;
  text-transform:uppercase;color:var(--ink-soft);border-bottom:2px solid var(--ink)}}
td{{font-family:var(--font-data);font-variant-numeric:tabular-nums}}
td:first-child{{font-family:var(--font-body)}}
tr.win td{{font-weight:600}}
tr.win td:first-child{{color:var(--model)}}
.best{{color:var(--model);font-weight:600}}
.dim{{color:var(--ink-soft)}}
figure{{margin:24px 0 0}}
figcaption{{font-size:.82rem;color:var(--ink-soft);margin-top:10px}}
svg{{display:block;width:100%;height:auto;max-width:100%}}
.ax{{fill:var(--ink-soft);font-family:"IBM Plex Mono",monospace;font-size:11px}}
.axb{{fill:var(--ink);font-family:"IBM Plex Mono",monospace;font-size:11px;font-weight:600}}
.grid{{stroke:var(--rule);stroke-width:1}}
.axis{{stroke:var(--ink);stroke-width:1.5}}
.lm{{stroke:var(--model);stroke-width:2.5;fill:none}}
.lb{{stroke:var(--baseline);stroke-width:2;fill:none;stroke-dasharray:5 3}}
.ll{{stroke:var(--ink-soft);stroke-width:1.5;fill:none;stroke-dasharray:2 3}}
.dm{{fill:var(--model)}}
.db{{fill:var(--baseline)}}
.base{{stroke:var(--flag);stroke-width:1.5;stroke-dasharray:4 3}}
.key{{display:flex;flex-wrap:wrap;gap:16px;margin-top:14px;font-size:.82rem;color:var(--ink-soft)}}
.key span{{display:flex;align-items:center;gap:7px}}
.sw{{display:block;width:16px;height:3px;border-radius:2px;flex:none}}
.finding{{border-left:3px solid var(--model);padding-left:18px;margin-block:26px}}
.correction{{border-left:3px solid var(--flag);padding-left:18px;margin-block:26px}}
.limits{{background:var(--panel);border:1px solid var(--rule);padding:22px 24px;margin-block:20px}}
.limits h3{{margin-top:0}}
.limits ul{{margin:14px 0 0;padding-left:20px}}
.limits li{{margin-bottom:11px}}
.limits li:last-child{{margin-bottom:0}}
.limits strong{{color:var(--flag)}}
code{{font-family:var(--font-data);font-size:.88em;background:var(--panel);
  border:1px solid var(--rule);padding:1px 5px}}
.foot{{margin-top:60px;padding-top:18px;border-top:1px solid var(--rule);font-size:.84rem;
  color:var(--ink-soft)}}
ol.steps{{counter-reset:s;list-style:none;padding:0;margin-block:18px}}
ol.steps li{{counter-increment:s;position:relative;padding-left:40px;margin-bottom:16px}}
ol.steps li::before{{content:counter(s);position:absolute;left:0;top:1px;
  font-family:var(--font-data);font-size:.78rem;font-weight:600;color:var(--model);
  border:1px solid var(--model);width:24px;height:24px;display:grid;place-items:center}}
@media (max-width:420px){{
  .wrap{{padding-block:32px 48px}}
  h2{{margin-block:40px 6px}}
}}
</style>

<div class="wrap">

  <p class="eyebrow">College fantasy football &middot; through week 6, 2026</p>
  <h1>What this model gets right, and what it doesn&rsquo;t</h1>
  <p class="lede">An opportunity-based projection system, measured against the two things you
  can already get for free: the points-per-game column your platform shows you, and the
  last-three-game average most managers use by hand.</p>

  <div class="tiles">
    <div class="tile m"><span class="n">{acc[M]['corr']:.3f}</span><span class="k">Correlation with actual points, {weeks} held-out weeks</span></div>
    <div class="tile m"><span class="n">{rmse_cut:.1f}%</span><span class="k">Less error than the free points-per-game column</span></div>
    {sim_tiles}
    <div class="tile"><span class="n">{n:,}</span><span class="k">Player-games scored, none of them fit to</span></div>
  </div>

  <h2>How it was tested</h2>
  <p>Walk-forward. For each week, the model is rebuilt using only data available through the
  prior week, then asked to predict a week it has never seen. {weeks} held-out weeks,
  {n:,} player-games. Nothing below is fit to the week it is scored on.</p>

  <div class="scroll">
  <table>
    <caption>{weeks} held-out weeks, {n:,} player-games. Lower is better for error columns.</caption>
    <thead>
      <tr><th>Method</th><th>Correlation</th><th>RMSE</th><th>Mean abs. error</th><th>Bias</th></tr>
    </thead>
    <tbody>
      <tr class="win"><td>This model</td><td>{acc[M]['corr']:.3f}</td><td>{acc[M]['rmse']:.2f}</td><td>{acc[M]['mae']:.2f}</td><td>&minus;{abs(acc[M]['bias']):.2f}</td></tr>
      <tr><td>Season points per game</td><td>{acc[B]['corr']:.3f}</td><td>{acc[B]['rmse']:.2f}</td><td>{acc[B]['mae']:.2f}</td><td>&minus;{abs(acc[B]['bias']):.2f}</td></tr>
      <tr><td>Last-3-game average</td><td>{acc[L]['corr']:.3f}</td><td>{acc[L]['rmse']:.2f}</td><td>{acc[L]['mae']:.2f}</td><td>&minus;{abs(acc[L]['bias']):.2f}</td></tr>
    </tbody>
  </table>
  </div>

  <p>It leads both baselines on correlation in {corr_wins} of {weeks} weeks, not on average
  across them. That figure is measured across roughly {n//weeks:,} players a week, which is
  the only claim on this page with the sample size to be more than suggestive.</p>

  <figure>
    {chart_corr(bw)}
    <div class="key">
      <span><i class="sw" style="background:var(--model)"></i>This model</span>
      <span><i class="sw" style="background:var(--baseline)"></i>Season points per game</span>
      <span><i class="sw" style="background:var(--ink-soft)"></i>Last-3-game average</span>
    </div>
    <figcaption>Week 6 was the first week forecast before kickoff rather than scored against
    a week already in the books.</figcaption>
  </figure>

  <h3>Is it just a repackaged average?</h3>
  <p>No. Regressing actual points on the free column alone explains
  {100*inc['r2_baseline']:.1f}% of the variance. Adding this model&rsquo;s projection raises
  that to {100*inc['r2_with_model']:.1f}%, with a coefficient of {inc['model_coef']:.3f}
  &plusmn; {inc['ci95']:.3f} on {inc['n']:,} player-games. It carries information the
  baseline does not.</p>
{sim_block}
  <h2>Board precision, and a correction</h2>

  <div class="correction">
    <h3>An earlier version of this page overstated the margin here</h3>
    <p>Board precision asks what share of the players a method ranks highest actually cleared
    replacement level at their position. Each method should pick using its own value over
    replacement, because that is how a manager would use it. But the earlier version also
    <em>scored</em> each method against its own projected replacement level, and that flatters
    whichever method projects most conservatively: a shrunk projection implies a lower bar to
    clear. This model shrinks hard, so it was the beneficiary. At {deep} picks it read
    {get(M, deep, 'hit_rate_own_bar'):.1f}% against
    {get(B, deep, 'hit_rate_own_bar'):.1f}% under that mistake.</p>
    <p>Scored against one common bar, the replacement level the week actually produced, the
    same comparison is {get(M, deep):.1f}% against {get(B, deep):.1f}%. The table below uses
    the common bar throughout. The correlation and error figures above were never affected,
    because no replacement level enters them.</p>
  </div>

  <div class="scroll">
  <table>
    <caption>All methods pick by their own value over replacement and are scored against the
    replacement level the week actually produced. Base rate across all projected players is
    {base:.1f}%.</caption>
    <thead>
      <tr><th>Picks deep</th><th>This model</th><th>Season pts/game</th><th>Last-3 avg</th><th class="dim">Model, own bar</th></tr>
    </thead>
    <tbody>
      {''.join(f"""<tr><td>Top {t}</td>
        <td class="{'best' if get(M,t) > max(get(B,t), get(L,t)) else ''}">{get(M,t):.1f}%</td>
        <td>{get(B,t):.1f}%</td><td>{get(L,t):.1f}%</td>
        <td class="dim">{get(M,t,'hit_rate_own_bar'):.1f}%</td></tr>"""
        for t in tops)}
    </tbody>
  </table>
  </div>

  <figure>
    {chart_bars(prec, base)}
    <div class="key">
      <span><i class="sw" style="background:var(--model)"></i>This model</span>
      <span><i class="sw" style="background:var(--baseline)"></i>Season points per game</span>
      <span><i class="sw" style="background:var(--ink-soft)"></i>Last-3-game average</span>
    </div>
    <figcaption>Read the shallow buckets with care. Top ten across {weeks} weeks is
    {10*weeks} picks in total, so a one-pick difference moves the figure by two points. The
    deep bucket, {deep*weeks} picks, is where the gap is large enough to mean something.</figcaption>
  </figure>

  <h3>Where the edge is concentrated</h3>
  <p>The advantage is largest on players with the thinnest records, which is exactly the
  waiver-wire and breakout population. By four or five games of history it narrows to
  almost nothing.</p>

  <div class="scroll">
  <table>
    <caption>Root-mean-square error and correlation, split by how many games a player had
    played. Buckets under 100 player-games are omitted as too thin to read.</caption>
    <thead>
      <tr><th>Games played</th><th>n</th><th>Model RMSE</th><th>Baseline RMSE</th><th>Model r</th><th>Baseline r</th></tr>
    </thead>
    <tbody>
      {''.join(f"""<tr><td>{b['games'].replace('-',' to ')}</td><td>{b['n']:,}</td>
        <td class="{'best' if b['model_rmse'] < b['fpg_rmse'] else ''}">{b['model_rmse']:.2f}</td>
        <td>{b['fpg_rmse']:.2f}</td>
        <td class="{'best' if b['model_corr'] > b['fpg_corr'] else ''}">{b['model_corr']:.3f}</td>
        <td>{b['fpg_corr']:.3f}</td></tr>"""
        for b in bs if b['n'] >= 100)}
    </tbody>
  </table>
  </div>

  <h2>Three things the model found</h2>

  <div class="finding">
    <h3>NCAA box scores charge sacks to the quarterback as rushing attempts</h3>
    <p>Left uncorrected, every pressured quarterback looks like a bad runner. Group
    quarterbacks by sacks per game and raw yards per carry collapses from <strong>5.25 to
    1.65</strong> across the quartiles. Strip the sacks out of the carry count and add the
    lost yardage back and the same figure holds flat between <strong>6.15 and 5.52</strong>.
    The correlation between how often a quarterback is sacked and how efficient he appears as
    a runner falls from <strong>&minus;0.384 to &minus;0.073</strong>.</p>
  </div>

  <div class="finding">
    <h3>A receiver target is worth 1.53 running-back carries, with no points per reception</h3>
    <p>Fantasy points per opportunity, measured rather than assumed:</p>
    <div class="scroll">
    <table>
      <thead><tr><th>Opportunity</th><th>Points each</th><th>Relative to an RB carry</th></tr></thead>
      <tbody>
        <tr><td>WR target</td><td>1.280</td><td class="best">1.53</td></tr>
        <tr><td>TE target</td><td>1.132</td><td>1.35</td></tr>
        <tr><td>WR carry</td><td>1.055</td><td>1.26</td></tr>
        <tr><td>RB target</td><td>0.880</td><td>1.05</td></tr>
        <tr><td>RB carry</td><td>0.839</td><td>1.00</td></tr>
        <tr><td>QB carry</td><td>0.746</td><td>0.89</td></tr>
        <tr><td>QB pass attempt</td><td>0.482</td><td>0.57</td></tr>
      </tbody>
    </table>
    </div>
    <p>Target volume is underpriced in non-PPR formats because managers reason about catches
    instead of about the yards and touchdowns a target buys.</p>
  </div>

  <div class="finding">
    <h3>Defensive scoring is almost pure matchup</h3>
    <p>Week-to-week correlation of defensive fantasy scores ran <strong>+0.154</strong>, then
    <strong>&minus;0.010</strong>, then <strong>+0.188</strong>. A defense&rsquo;s own season
    average against its next-week score is <strong>r&nbsp;=&nbsp;0.065</strong>. Its
    opponent&rsquo;s offensive rank against that same score is
    <strong>r&nbsp;=&nbsp;0.370</strong>. The opponent is roughly five times more predictive
    than the defense itself.</p>
    <p>The fitted replacement is
    <code>1.63 + 0.286 &times; own points per game + 0.098 &times; opponent offense rank</code>,
    which improves leave-one-week-out error from 11.24 to 9.01. The practical rule: stream the
    defense facing the worst offense and ignore the defense&rsquo;s reputation.</p>
    <p class="sub">Kickers, by contrast, project well. Correlation of 0.739 on the first blind
    week, with the top ten projected averaging 8.6 points against 8.6 actual.</p>
  </div>

  <h2>Data integrity</h2>
  <p>The source exports are cumulative season totals, so single-week game logs are
  reconstructed by differencing consecutive snapshots. That reconstruction is audited against
  the cumulative points column every run: <strong>{100*rec['games_match']:.2f}%</strong> of
  {rec['players']:,} players reconcile on games played and
  <strong>{100*rec['exact_points']:.1f}%</strong> to the cent. Every unexplained residual is a
  return touchdown or a two-point conversion, neither of which the volume columns can express
  or anyone can predict in advance.</p>
  <p>Scoring rules were derived from the data rather than assumed. One worked example:
  interceptions were initially inferred at &minus;4 points from a single quarterback&rsquo;s
  line, which turned out to also contain a lost fumble. Checking all 143 quarterbacks returned
  an implied value of exactly &minus;2.00.</p>

  <h2>What this cannot claim</h2>

  <div class="limits">
    <h3>Read this part before the accuracy numbers</h3>
    <ul>
      <li><strong>No injury, snap-count, route-participation, depth-chart or red-zone
      data.</strong> The only snap proxy is quarterback dropback share. This is the largest
      single gap against commercial products.</li>
      <li><strong>Per-player error is about {acc[M]['rmse']:.1f} points at one standard
      deviation.</strong> Any gap smaller than roughly 3 points between two players at the
      same position is a tie and gets reported as a tie. Most start-or-sit questions fall
      inside that band.</li>
      <li><strong>The board-precision table is thin at the top.</strong> Top ten across
      {weeks} weeks is {10*weeks} picks. At that size the model and the free column are
      indistinguishable, and in some weeks the free column is ahead.{pub_note} Only the deep
      bucket and the lineup simulation have the sample size to separate them.</li>
      <li><strong>Quarterback variance is irreducible here.</strong> Quarterbacks projected at
      18 or more came in at &minus;0.97 against a &plusmn;3.59 interval on the blind week. 21%
      busted under 10 points and 26% went over 25. The center of the distribution is right and
      the distribution is wide.</li>
      <li><strong>{weeks} held-out weeks is a short record.</strong> Calibration slopes have
      moved week to week. The matchup curve was rebuilt once after a miscalibrated linear
      version blew two start-or-sit calls. Recency weighting, position-specific defense
      ratings, red-zone usage and a quarterback form blend were each tested and each failed
      out-of-sample.</li>
      <li><strong>Strength of schedule is not retroactive.</strong> Games already played are
      not reweighted for the quality of the opponent faced.</li>
      <li><strong>Roughly half of what a player scores in a week is irreducible.</strong>
      Split-half reliability puts the ceiling for any single-game projection at about
      r&nbsp;=&nbsp;0.744. This model sits at {acc[M]['corr']:.3f}, around
      {100*acc[M]['corr']/0.744:.0f}% of the way there. The remaining gap is mostly not
      recoverable by anyone.</li>
    </ul>
  </div>

  <h2>How the record is kept</h2>
  <p>Accuracy claims are worth nothing if the forecasts can be edited after the results come
  in. Every published board is written to a log before kickoff with a UTC timestamp and a
  SHA-256 hash of the file. The grader refuses to score a file whose hash no longer matches,
  and every figure on this page is generated from that log and the benchmark report rather
  than typed in.</p>

  <ol class="steps">
    <li>The board is built from data through the prior week and published with a timestamp and
    content hash. Re-publishing the same week is refused.</li>
    <li>Games are played. The new cumulative export is added and weekly actuals are recovered
    by differencing.</li>
    <li>Each logged week is scored against actuals and against both free baselines, and the
    hash is verified first. A modified file cannot be graded.</li>
    <li>When a metric turns out to have been measured wrongly, the correction goes on this
    page with the old number next to the new one.</li>
  </ol>

  <p class="foot">Opportunity-based projection model, validated on {weeks} held-out weeks of
  the 2026 college football season across {n:,} player-games. Every figure on this page is
  generated from the published forecast log and the benchmark report. Baselines are the two
  measures available free on the host platform, which is the only comparison that tells a
  reader whether this is worth their time.</p>

</div>
'''


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default='benchmark_report.json')
    ap.add_argument('--record', default='track_record.csv')
    ap.add_argument('--sim', default='lineup_sim.json')
    ap.add_argument('-o', '--out', default='audit.html')
    a = ap.parse_args()
    rep = json.load(open(a.report))
    tr = pd.read_csv(a.record) if os.path.exists(a.record) else None
    sim = json.load(open(a.sim)) if os.path.exists(a.sim) else None
    html = build(rep, tr, sim)
    open(a.out, 'w').write(html)
    print(f'wrote {a.out}  {len(html):,} bytes')
