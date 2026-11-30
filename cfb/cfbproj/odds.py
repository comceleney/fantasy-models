#!/usr/bin/env python3
"""Betting lines, and the team-name mapping they need.

A team's implied points are half the game total minus half its spread, which is the
market's own forecast of how much scoring that offence will do. It is the only input
the model has that looks forward rather than backward.

The Odds API names teams in full with the mascot attached ("Western Michigan
Broncos") and Fantrax uses its own abbreviations ("WestMI"), so the two have to be
joined. The original build carried a hand-maintained alias table that was lost with
the container; this rebuilds the mapping from the exports themselves, which is both
less work and less likely to rot.
"""
import datetime
import json
import os
import re
import urllib.parse
import urllib.request

SPORT = 'americanfootball_ncaaf'
BASE = 'https://api.the-odds-api.com/v4/sports/%s/odds/' % SPORT


def fetch(api_key, out_path, regions='us', markets='spreads,totals'):
    """Pull current lines and write them to disk with the pull time recorded."""
    q = urllib.parse.urlencode(dict(apiKey=api_key, regions=regions, markets=markets,
                                    oddsFormat='american'))
    with urllib.request.urlopen(BASE + '?' + q, timeout=60) as r:
        games = json.load(r)
        used = r.headers.get('x-requests-used')
        left = r.headers.get('x-requests-remaining')
    blob = dict(pulled_utc=datetime.datetime.utcnow().isoformat() + 'Z',
                n_games=len(games), credits_used=used, credits_remaining=left,
                games=games)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(blob, f)
    return blob


def newest_pull(folder='data/odds', week=None):
    """The most recent pull on disk, by modification time rather than by filename.

    Sorting filenames alphabetically returned the OLDEST pull three separate times in
    the original build, each time silently projecting a week on stale lines, so this
    goes by mtime and nothing else.
    """
    pat = 'wk%02d_' % week if week else ''
    files = [os.path.join(folder, f) for f in os.listdir(folder)
             if f.startswith(pat) and f.endswith('.json')]
    if not files:
        raise FileNotFoundError('no odds pull in %s matching %r' % (folder, pat))
    return max(files, key=os.path.getmtime)


def _norm(s):
    s = re.sub(r'[^a-z0-9 ]', ' ', str(s).lower())
    return ' '.join(s.split())


# Mascots are stripped by matching the longest full name that prefixes the API's
# string, so no mascot list has to be maintained.
def team_map(defense_csv, cum):
    """full team name -> Fantrax abbreviation, built from the two exports.

    Both exports name the same opponent by the same abbreviation in a given week. The
    defense export knows each team's full name and its opponent's abbreviation; the
    player export knows each team's own abbreviation and its opponent's. Since a team
    has exactly one opponent in a week, matching on the opponent abbreviation pairs a
    full name with its abbreviation uniquely, with no alias table to maintain.

    Teams on bye carry no opponent and so cannot be mapped this week. That is
    harmless: a team on bye has no line either.
    """
    import pandas as pd
    dd = pd.read_csv(defense_csv, thousands=',')

    def opp_abbrev(o):
        m = re.match(r"\s*@?([A-Za-z0-9&.\'\- ]+?)\s*\(", str(o))
        return m.group(1).strip() if m else None

    by_opp = {}
    for t, o in cum[['Team', 'Opponent']].dropna().drop_duplicates('Team').values:
        a = opp_abbrev(o)
        if a:
            by_opp.setdefault(a, []).append(t)
    out = {}
    for _, r in dd.iterrows():
        full = str(r.get('Player', '')).strip()
        a = opp_abbrev(r.get('Opponent', ''))
        if not a or not full:
            continue
        cands = by_opp.get(a, [])
        if len(cands) == 1:
            out[_norm(full)] = cands[0]
    return out


def _full_of(pairs, abbrev):
    for full, a in pairs.items():
        if a == abbrev:
            return full
    return None


def this_slate(pull):
    """Drop games after the Monday following the pull.

    From championship week the feed carries next week's title games, and
    implied_points averages every game a team has. Added 27 November 2026, after
    Utah's line against West Virginia came out 14 points low, blended with the
    Big 12 final.
    """
    import datetime as _dt
    t0 = _dt.datetime.fromisoformat(pull['pulled_utc'].replace('Z', '+00:00'))
    end = (t0 + _dt.timedelta(days=(7 - t0.weekday()) % 7 or 7)).replace(hour=12, minute=0, second=0, microsecond=0)
    out = dict(pull)
    out['games'] = [g for g in pull['games']
                    if _dt.datetime.fromisoformat(g['commence_time'].replace('Z', '+00:00')) < end]
    out['dropped_next_slate'] = len(pull['games']) - len(out['games'])
    return out


def implied_points(pull, mapping):
    """Fantrax abbreviation -> implied points, averaged across books."""
    games = pull['games'] if isinstance(pull, dict) else pull
    out = {}
    for g in games:
        tot, spread = [], {}
        for bk in g.get('bookmakers', []):
            for mk in bk.get('markets', []):
                if mk['key'] == 'totals':
                    for oc in mk['outcomes']:
                        if oc['name'] == 'Over':
                            tot.append(oc['point'])
                elif mk['key'] == 'spreads':
                    for oc in mk['outcomes']:
                        spread.setdefault(oc['name'], []).append(oc['point'])
        if not tot or not spread:
            continue
        t = sum(tot) / len(tot)
        for name, pts in spread.items():
            sp = sum(pts) / len(pts)
            ab = mapping.get(_norm(name)) or _best(name, mapping)
            if ab:
                out[ab] = t / 2.0 - sp / 2.0
    return out


def _best(name, mapping):
    """Longest mapped name that is a prefix of the API's team string."""
    n = _norm(name)
    hits = [(len(k), v) for k, v in mapping.items() if k and n.startswith(k)]
    return max(hits)[1] if hits else None


def slate(cum):
    """The set of unordered team pairs playing this week, from the export's fixtures.

    The API returns everything the books have posted, which late in the season means
    next week's games too. Filtering against the host's own fixture list is what stops
    a team's line being overwritten by a game it has not played yet. This was a real
    failure in the original build: a Thursday pull carried 64 games with 20 duplicated
    teams and silently projected several of them on the wrong week's line.
    """
    pairs = set()
    for t, o in cum[['Team', 'Opponent']].dropna().drop_duplicates('Team').values:
        m = re.match(r"\s*@?([A-Za-z0-9&.'\- ]+?)\s*\(", str(o))
        if m:
            pairs.add(frozenset((t, m.group(1).strip())))
    return pairs


def games_this_week(pull, mapping, cum):
    """Only the pulled games whose two teams actually face each other this week."""
    want = slate(cum)
    games = pull['games'] if isinstance(pull, dict) else pull
    keep, dropped = [], 0
    for g in games:
        a = mapping.get(_norm(g.get('home_team', ''))) or _best(g.get('home_team', ''), mapping)
        b = mapping.get(_norm(g.get('away_team', ''))) or _best(g.get('away_team', ''), mapping)
        if a and b and frozenset((a, b)) in want:
            keep.append(g)
        else:
            dropped += 1
    return keep, dropped
