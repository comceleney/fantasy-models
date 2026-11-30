# cbbproj v2: fantasy college basketball projections

Weekly workflow:

1. Pull data: `CBBD_KEY="..." python3 cbb_pull.py` (writes `cbb_data/`)
2. Export Fantrax Players CSV
3. Project: `python3 -I run.py cbb_data players.csv out [YYYY-MM-DD]`
4. Optional re-grade: `python3 -I backtest.py` functions (see BACKTEST.md)

## How a projection is built (per player, per game)

- **Minutes**: recency-weighted (half-life 4 games), lightly shrunk to role. Each past game is first
  normalized for its final margin (starters lose 0.16 min per point of blowout; bench gains), then the
  upcoming game's expected margin from team ratings is applied. Each team's expected rotation is
  scaled halfway toward 200 minutes.
- **Rates per on-court possession**: rebounds, assists, steals, blocks, turnovers and shot attempts,
  plus points per shot attempt. Past games are deflated by that opponent's defense and venue, then
  shrunk toward position x minutes-tier priors (pseudo-possessions tuned per stat; steals shrink most,
  shooting efficiency far more than shot volume).
- **Context**: opponent defense per stat, both teams' pace, home/away/neutral, all from ridge ratings
  refit on every run with a period term for early-season league drift.
- **Availability**: P(plays) from missed-game streak, share of team games played, last minutes.
- **Ranges**: P10/P90 from held-out residuals by projection level (80.1% coverage). Weekly ranges sum
  games as independent (measured within-player residual correlation: -0.01).
- **Non-D-I opponents**: count in Fantrax but have no box scores; projected at 1.17x a normal game.

## Output columns (board.csv)

- `talent_fpg`: per-game projection vs an average D-I opponent on a neutral floor, league pace. Use for rankings.
- `p_play`: chance he plays his team's next game.
- `this_week_*` / `next_week_*`: games, expected FP (availability-weighted, opponent/venue specific), P10, P90, opponents.
  Weeks assume Mon-Sun scoring periods.

team_rankings.csv: `lineup_talent` = best legal 16 by talent; weekly columns = sum over days of each day's best legal 16 among players with a game.
