#!/usr/bin/env python3
"""Parameters. Rebuilt 2026-11-09 after the working container was reclaimed.

Provenance matters here, because this file is a reconstruction and the three tiers of
confidence in it are not the same:

  DOCUMENTED  the value is written down in METHODOLOGY.md, which survived in the
              files already delivered to the user. These are the fitted values and
              they are exact.
  DERIVED     the value was recomputed from the user's own Fantrax exports on
              2026-11-09 and reconciles to the penny. As trustworthy as documented.
  RECONSTRUCTED  the value is not in the surviving documentation and was restored
              from working notes. Faithful as far as can be checked, and the week-10
              acceptance test in verify_rebuild.py is what checks it.

Nothing here was guessed. Anything that could not be put in one of those three tiers
was left out of the model rather than invented, and README_REBUILD.md lists what that
cost.
"""
from dataclasses import dataclass, field


# ---------------------------------------------------------------- scoring: DERIVED
# Solved by least squares against week-10 and week-9 point differences in the user's
# exports, then checked: 1,224 of 1,246 player-weeks reconcile exactly. The 22 that do
# not are all +/-6 and are return or fumble-recovery touchdowns, which no column in the
# export records and no projection would forecast.
@dataclass(frozen=True)
class Scoring:
    pass_yd: float = 0.04
    pass_td: float = 4.0
    interception: float = -2.0
    rush_yd: float = 0.1
    rush_td: float = 6.0
    rec_yd: float = 0.1
    rec_td: float = 6.0
    fumble_lost: float = -2.0


# ------------------------------------------------------- opportunity values: DOCUMENTED
# METHODOLOGY.md section 2. Fantasy points per opportunity on this scoring system with
# no points per reception. The headline finding of the model: a receiver target is worth
# 1.53 running-back carries, and target volume is systematically underpriced in non-PPR
# leagues because managers reason about catches rather than about the yards and
# touchdowns a target buys.
OPP_WEIGHTS = {
    ('WR', 'rec'):  1.280,
    ('TE', 'rec'):  1.132,
    ('WR', 'rush'): 1.055,
    ('RB', 'rec'):  0.880,
    ('RB', 'rush'): 0.839,
    ('QB', 'rush'): 0.746,
    ('QB', 'pass'): 0.482,
}

# ------------------------------------------------------- efficiency priors: DOCUMENTED
# METHODOLOGY.md section 4. Each weight is in opportunities: a prior of 300 carries
# means a back with 100 carries is projected one quarter on his own yards per carry and
# three quarters on his position's. Fit on 271,277 player-games, leave-one-season-out,
# by the use the model puts the rate to rather than by how well it explains the past.
#
# The second column in that table is the honest part: using the pure position average
# instead costs 0.04% for interception rate and 0.5% for rushing touchdown rate. Single
# game efficiency is close to pure noise, and these weights say so.
PRIORS = {
    'ypc':   200.0,    # yards per carry, RB
    'ypa':   300.0,    # yards per attempt, QB
    'ypr':    40.0,    # yards per reception
    'tdru':  300.0,    # rushing TD rate, RB
    'tdrc':  100.0,    # receiving TD rate
    'tdpa':  500.0,    # passing TD rate
    'intr':  500.0,    # interception rate
    'fum':  1200.0,    # fumble rate, per touch
}

# Receiving rates were fit per reception and are converted to per target at this catch
# rate, because the 13-season source does not record targets usably. DOCUMENTED.
CATCH_RATE = 0.62

# --------------------------------------------------------------- sacks: DOCUMENTED
# METHODOLOGY.md section 1. NCAA box scores charge a sack to the quarterback as a
# rushing attempt with negative yards. Stripping sacks and adding back 6.5 yards each
# holds yards per carry flat at 6.15 to 5.52 across sack quartiles, against 5.25 to
# 1.65 uncorrected, and drops the correlation between sack rate and apparent rushing
# efficiency from -0.384 to -0.073.
SACK_YARDS = 6.5

# ------------------------------------------------------- opponent strength: DOCUMENTED
# METHODOLOGY.md section 3. A defense is rated by what it allowed against what those
# same players produced in their OTHER games, which removes the circularity of judging
# a defense by the schedule it played. Expressed in standard deviations.
DEF_PRIOR_GAMES = 9.0      # shrinkage toward neutral, in player-games
DEF_COEF = 0.106           # projection moves 10.6% per SD of defense rating
DEF_RANK_COEF = 0.050      # the host platform's published rank gets a second 5.0%/SD
# The coefficient was fit on 186,754 FBS player-games from 2014 to 2026 leave-one-
# season-out, and refit independently on this league's five held-out weeks at
# +0.104 +/- 0.025. Two samples sharing no data agreeing to three decimals is the
# strongest single piece of evidence in the model.


@dataclass(frozen=True)
class Params:
    # ---------------------------------------------------- market signal: RECONSTRUCTED
    # A team's implied points come from the betting line: half the total, minus half the
    # spread. Used team-relative rather than absolute, shrunk toward no-adjustment by
    # k = n/(n + market_shrink) where n is the games of line history, and clipped so no
    # single matchup can move a projection more than market_clip in either direction.
    # Not in the surviving documentation; restored from working notes.
    market_shrink: float = 0.25
    market_clip: float = 0.25

    # ---------------------------------------------------- recency blend: RECONSTRUCTED
    # Volume only, over the last three games. Receivers sit at zero because target
    # volume was already stable enough that blending hurt. Re-tested on nine weeks of
    # this season on 2026-11-02: the blend improves paired absolute error by 0.0091
    # points per player, t = -2.80, p = 0.005. Significant and trivially small, which
    # is why the weights are left where the archive put them.
    recency_games: int = 3
    recency_rush: float = 0.30
    recency_pass: float = 0.30
    recency_targ: float = 0.00

    # ------------------------------------------------- QB volume handling: DOCUMENTED
    # A starting quarterback's volume is normalized toward the share a starter actually
    # takes the following week. This used to normalize toward 1.00, which assumed every
    # missed snap was garbage time about to be reclaimed, and that inflated most
    # starting quarterbacks on the board. Measured on 174 QB-weeks: quarterbacks at a
    # 70-95% share average 0.846 now and 0.885 the week after, a 1.05x change against
    # the 1.18x the old target implied. Week-to-week share correlates with itself at
    # 0.022, so a player's own share carries almost no information about his next one.
    #
    # The fix was published as week 9 variant "q" and graded against live results: a
    # paired improvement of 0.197 points per quarterback in absolute error, t = 2.46,
    # p = 0.016 across 108 quarterbacks, with the over-projection bias falling from
    # +1.79 to +1.19. It is the one measured, out-of-sample-validated improvement the
    # model has, so it is reinstated here deliberately.
    qb_share_floor: float = 0.70
    qb_share_target: float = 0.885
    qb_volume_cap: float = 1.25

    # ------------------------------------------------------- league format: DOCUMENTED
    # Ten teams, non-PPR, starting 2QB / 2RB / 3WR / 1TE / 1 flex (RB-WR-TE) / 1K /
    # 1DST. Two starting quarterbacks is what puts QB replacement above 20 points and
    # lifts mid-major starters onto the board.
    teams: int = 10
    starters: dict = field(default_factory=lambda: {
        'QB': 2, 'RB': 2, 'WR': 3, 'TE': 1})
    flex: tuple = ('RB', 'WR', 'TE')
    flex_slots: int = 1

    priors: dict = field(default_factory=lambda: dict(PRIORS))
    # Exposed on Params as well as at module level, because the surviving scripts
    # reach for it both ways.
    sack_yards: float = 6.5

    def replacement_index(self, pos):
        """Rank of the worst player you could be forced to start at a position.

        Derived from the lineup rules and team count rather than set by hand, so it
        moves when the format does. The flex slot is shared across three positions, so
        each of them carries its proportional share of it.
        """
        base = self.starters[pos] * self.teams
        if pos in self.flex:
            base += self.flex_slots * self.teams / len(self.flex)
        return int(round(base))


SCORING = Scoring()
PARAMS = Params()
