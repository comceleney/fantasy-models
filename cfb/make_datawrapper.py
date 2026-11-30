#!/usr/bin/env python3
"""Datawrapper-ready CSVs for the week's board.

Datawrapper table columns render one bar per cell, so the sheet's stacked CAR/AIR bar
cannot cross over as-is. The split is kept as two plain numeric columns and the total
weighted opportunity is given its own column, which is the one to turn into the in-cell
bar and colour by position.

Numbers are written bare, with no plus signs, thousands separators or units, because
anything else makes Datawrapper read the column as text and refuse to draw a bar. Sign
display and decimals are set in Datawrapper's own number formatting.

  python make_datawrapper.py
"""
import csv
import json

import glob

import pandas as pd

D = json.load(open('board_data.json'))
WEEK = D['week_no']
# Floors and ceilings live in the sealed forecast when it came from the revised model.
_fc = pd.read_csv(sorted(glob.glob('forecasts/week%02d*.csv' % WEEK))[-1])
RANGE = ({(p, t): (round(lo, 1), round(hi, 1)) for p, t, lo, hi in
          zip(_fc.Player, _fc.Team, _fc.floor, _fc.ceil)} if 'floor' in _fc.columns else {})

# Spelled out, because the sheet's one-letter marks mean nothing outside the sheet.
STATUS = {'season': 'Out for season', 'benched': 'Benched', 'out': 'Out',
          'doubtful': 'Doubtful', 'questionable': 'Questionable',
          'probable': 'Probable', 'downgrade': 'Situation worsened'}


def rows(key):
    out = []
    for r in D[key]:
        o, iv = r.get('opp') or {}, r.get('iv') or {}
        rec = {
            'Rank': r['rk'],
            'Player': r['p'],
            'Team': r['t'],
            'Pos': r['pos'],
        }
        if key == 'week':
            rec['Opponent'] = ('' if r['Home'] else '@') + r['Opp']
        else:
            rec['Games'] = r.get('GP', '')
        rec['Proj'] = round(r['v'], 1)
        rec['Value'] = round(r['vor'], 1)
        rec['Opportunity'] = round(o.get('carry', 0) + o.get('air', 0), 1)
        rec['Carries'] = o.get('n_carry', '')
        # Dropbacks for a quarterback, targets for everyone else, so the header has to
        # cover both. "Targets" alone quietly mislabels every QB row in the table.
        rec['Throws/Targets'] = o.get('n_air', '')
        # Floor and ceiling are the calibrated 80% bounds. Left blank rather than
        # zero-filled where a player had too little history to simulate, so a reader
        # never mistakes a missing interval for a floor of nothing.
        lo, hi = RANGE.get((r['p'], r['t']), ('', '')) if key == 'week' else ('', '')
        rec['Floor'] = iv.get('lo80', lo)
        rec['Ceiling'] = iv.get('hi80', hi)
        rec['Status'] = STATUS.get(r.get('inj'), '')
        out.append(rec)
    return out


def write(name, data):
    with open(name, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print('  %-34s %d rows, %d columns' % (name, len(data), len(data[0])))


print('Datawrapper files for week %d:' % WEEK)
if D.get('final'):
    write('datawrapper_week%02d_thisweek.csv' % WEEK, rows('week'))
else:
    write('datawrapper_week%02d_thisweek.csv' % WEEK, rows('week'))
    write('datawrapper_week%02d_restofseason.csv' % WEEK, rows('ros'))

S = json.load(open('streaming.json'))
st = [{'Player': x['p'], 'Team': x['t'], 'Pos': x['pos'], 'Opponent': x['opp'],
       'Proj': round(x['v'], 1), 'Value': round(x['vor'], 1)}
      for x in (S['starts'] or S.get('near', []))]
if not st:
    # no widely available skill player clears replacement this week: list the DST and K streams
    st = ([{'Player': x['p'], 'Team': '', 'Pos': 'DST', 'Opponent': x['opp'], 'Proj': round(x['proj'], 1),
            'Value': None} for x in S['defense'][:3]]
          + [{'Player': x['p'], 'Team': x['t'], 'Pos': 'K', 'Opponent': x['opp'], 'Proj': round(x['proj'], 1),
              'Value': None} for x in S['kicker'][:3]])
write('datawrapper_week%02d_streamers.csv' % WEEK, st)
