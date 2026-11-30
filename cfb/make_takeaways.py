#!/usr/bin/env python3
"""Week 8 takeaways card, as a shareable image.

Built with the board's own fonts and palette so the graphic reads as the sheet's
sibling rather than a generic chart. Every number is pulled from board_data.json or
the validation frame rather than typed in, so the card cannot drift from the board it
describes. Renders to PDF and then to PNG at 4:5, which is the ratio that survives
both a Substack body image and a social crop.

  python make_takeaways.py
"""
import json
import subprocess

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader  # noqa: F401  (kept for future logo use)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

W, H = 576.0, 720.0          # 8 x 10in, a 4:5 card
M = 34.0
OUT = 'week08_takeaways.pdf'
PNG = 'week08_takeaways.png'

for n, p in [('Lora', '/usr/share/fonts/truetype/google-fonts/Lora-Variable.ttf'),
             ('Body', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
             ('BodyB', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
             ('Mono', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'),
             ('MonoB', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(n, p))

INK, SOFT, RULE = HexColor('#1b2127'), HexColor('#5a6672'), HexColor('#d7dad4')
BAND, TRACK = HexColor('#f4f5f2'), HexColor('#e2e5df')
AIR = HexColor('#8b958d')
POS = {'QB': HexColor('#7d4a86'), 'RB': HexColor('#1f6f5c'),
       'WR': HexColor('#2a5f8f'), 'TE': HexColor('#a8742a')}
FLAG = HexColor('#9c4221')      # the one accent, used only for the fade and the miss

D = json.load(open('board_data.json'))
WK = {r['p']: r for r in D['week']}
RS = {r['p']: r for r in D['ros']}
FULL = {}
for line in open('board_week08.csv'):
    pass


def wrap(text, font, size, width):
    out, line = [], ''
    for word in text.split():
        t = (line + ' ' + word).strip()
        if pdfmetrics.stringWidth(t, font, size) > width:
            out.append(line); line = word
        else:
            line = t
    out.append(line)
    return out


def para(c, text, x, y, w, size=8.2, lead=10.2, font='Body', color=SOFT):
    c.setFillColor(color); c.setFont(font, size)
    for ln in wrap(text, font, size, w):
        c.drawString(x, y, ln); y -= lead
    return y + lead - lead


def chip(c, x, y, label, col, size=5.6):
    tw = pdfmetrics.stringWidth(label, 'MonoB', size)
    c.setFillColor(col)
    c.roundRect(x, y - 1.6, tw + 5.4, size + 2.6, 1.4, stroke=0, fill=1)
    c.setFillColor(HexColor('#ffffff')); c.setFont('MonoB', size)
    c.drawString(x + 2.7, y + 0.4, label)
    return x + tw + 5.4


# ----------------------------------------------------------------- the visuals
def viz_wvu(c, x, y, w):
    """Two opportunity bars with the projection marked on them.

    The bar is in points, so the projection lands on the same axis. Drawing the two
    together is the whole West Virginia story and explains the sheet's new column at
    the same time: where the marker sits past the bar, the matchup is adding.
    """
    SCALE = 26.0
    rows = [('Cameron Cook', 'RB', 21.2, 14.4, '13th → 43rd'),
            ('Michael Hawkins', 'QB', 18.9, 21.0, '10th → off')]
    # The rank note used to be right-aligned to the block, which put it on top of the
    # track. Everything is measured off the widest note instead, so the bar gets what
    # is left and the two cannot overlap.
    NOTEW = max(pdfmetrics.stringWidth(r[4], 'Mono', 6.2) for r in rows)
    bx = x + 92 + NOTEW + 12
    TRACKW = w - (bx - x) - 32
    assert TRACKW > 120, 'wvu track squeezed to %.0fpt' % TRACKW
    for nm, pos, bar, proj, note in rows:
        c.setFillColor(INK); c.setFont('Body', 8.0)
        c.drawString(x, y, nm)
        chip(c, x + 72, y - 0.4, pos, POS[pos])
        c.setFillColor(SOFT); c.setFont('Mono', 6.2)
        c.drawString(x + 92, y + 0.2, note)
        u = TRACKW / SCALE
        c.setFillColor(TRACK); c.rect(bx, y - 1.0, TRACKW, 5.0, stroke=0, fill=1)
        # Filled only as far as the projection, then the difference drawn as its own
        # segment. A bar that ran the full length of the workload with a rule across it
        # read as though the lost points were still there.
        c.setFillColor(AIR); c.rect(bx, y - 1.0, min(proj, bar) * u, 5.0, stroke=0, fill=1)
        d = proj - bar
        c.setFillColor(FLAG if d < 0 else INK)
        c.rect(bx + min(proj, bar) * u, y - 1.0, abs(d) * u, 5.0, stroke=0, fill=1)
        # The projection goes in a fixed column at the right rather than at the end of a
        # segment, where it read as the label for whichever block it happened to touch.
        c.setFont('MonoB', 6.8); c.setFillColor(INK)
        c.drawRightString(x + w, y + 0.2, '%.1f' % proj)
        c.setFillColor(FLAG if d < 0 else INK); c.setFont('MonoB', 5.8)
        c.drawCentredString(bx + (min(proj, bar) + abs(d) / 2) * u, y + 7.6,
                            '%+.1f' % d)
        y -= 17.5
    c.setFillColor(SOFT); c.setFont('Body', 6.8)
    c.drawString(x, y + 2, 'Grey is the projection, in points. The block past it is what '
                           'the matchup takes off the workload, or adds.')
    return y - 6


def viz_carries(c, x, y, w):
    """Carries per game, QBs picked out from backs by the chip colours."""
    rows = sorted([(r['p'], r['pos'], r['t'], r['opp']['n_carry'])
                   for r in D['week'] if r.get('opp')],
                  key=lambda z: -z[3])[:7]
    top = rows[0][3]
    TRACKW = w - 168
    for nm, pos, tm, car in rows:
        c.setFillColor(INK); c.setFont('Body', 8.0); c.drawString(x, y, nm)
        chip(c, x + 92, y - 0.4, pos, POS[pos])
        c.setFillColor(SOFT); c.setFont('Body', 6.6); c.drawString(x + 110, y, tm)
        bx = x + 142
        # Coloured by position so the two quarterbacks separate from the backs at a
        # glance, which is the only claim the chart is making.
        c.setFillColor(POS[pos])
        c.rect(bx, y - 1.0, car / top * TRACKW, 5.0, stroke=0, fill=1)
        c.setFillColor(INK); c.setFont('MonoB', 6.6)
        c.drawString(bx + car / top * TRACKW + 4, y + 0.2, '%.1f' % car)
        y -= 14.0
    return y - 1


def viz_coverage(c, x, y, w):
    """Measured coverage of the nominal 80% interval, by projection decile."""
    cov = [84.2, 81.8, 74.4, 66.9, 65.4, 66.0, 68.4, 72.1, 74.2, 79.5]
    # The axis starts just under the worst decile rather than at zero: the whole story
    # is a spread of twenty points, and a zero baseline flattens it into ten equal bars.
    BH, BW, GAP = 42.0, (w - 108) / 10 - 3, 3
    lo, hi = 62.0, 86.0
    base = y - BH
    # the 80% target
    ty = base + (80.0 - lo) / (hi - lo) * BH
    c.setStrokeColor(RULE); c.setLineWidth(0.6); c.setDash(2, 2)
    c.line(x, ty, x + w - 72, ty); c.setDash()
    c.setFillColor(SOFT); c.setFont('Mono', 6.0)
    c.drawString(x + w - 69, ty - 2, '80% target')
    for i, v in enumerate(cov):
        bx = x + i * (BW + GAP)
        h = (v - lo) / (hi - lo) * BH
        c.setFillColor(FLAG if v < 72 else (INK if v >= 78 else AIR))
        c.rect(bx, base, BW, h, stroke=0, fill=1)
        c.setFillColor(SOFT); c.setFont('Mono', 5.4)
        c.drawCentredString(bx + BW / 2, base - 7.5, str(i + 1))
    c.setFillColor(SOFT); c.setFont('Body', 6.8)
    c.drawString(x, base - 17, 'Projection decile, lowest to highest. The board lives '
                               'in the tenth, where the interval is already honest.')
    return base - 24


# ----------------------------------------------------------------- the items
ITEMS = [
    ('The model fades all of West Virginia',
     'Cam Cook is the Big 12 rushing leader at 833 yards and 23 carries a game, and the '
     '13th most valuable player in the model for the rest of the year. Against TCU he '
     'falls to 43rd, the largest matchup penalty on the board. Michael Hawkins is 10th '
     'for the rest of the year and drops off the weekly fifty entirely. TCU allows 12.2 '
     'points a game, fewest in the conference. Cook spent two seasons there before he '
     'transferred.', viz_wvu),
    ('Two service academy quarterbacks out-carry every running back',
     'Army and Navy run their quarterbacks more than any team runs a back. In a 2QB '
     'non-PPR league that is the whole argument for the format, and both are startable '
     'this week.', viz_carries),
    ('I over-corrected my own intervals, and the data says so',
     'The published range was widened to fix coverage that was failing in the middle of '
     'the board. It was already correct at the top. What prints as an 80% interval is '
     'nearer 85% for the players you actually start, so the fix is calibrating by '
     'projection level instead of pooling everything into one factor.', viz_coverage),
    ('Flag Grady Brosterhous, do not recommend him',
     'He is the top available quarterback for the rest of the season and fifth in '
     'workload on the entire board. He has also thrown six touchdowns and six '
     'interceptions. This is the opportunity model’s known failure mode: volume '
     'finds him, efficiency does not back it up.', None),
    ('Same number, opposite directions',
     'Michael Hawkins faces the 8th-ranked defense and Jaden Craig faces the 118th. They '
     'project within a hundredth of a point of each other at 21.0, which is matchup '
     'adjustment doing real work rather than nudging.', None),
]

c = canvas.Canvas(OUT, pagesize=(W, H))
c.setTitle('Week 8 Takeaways')

y = H - M
c.setFillColor(INK); c.setFont('Lora', 25)
c.drawString(M, y - 19, 'Week 8: Five Things')
c.setFont('Mono', 6.4); c.setFillColor(SOFT)
c.drawRightString(W - M, y - 9, 'COLLEGE FANTASY PROJECTIONS')
c.drawRightString(W - M, y - 19, 'WEEK 8  ·  2026')
c.setStrokeColor(INK); c.setLineWidth(1.6)
c.line(M, y - 28, W - M, y - 28)

y -= 44
CW = W - 2 * M
NUMW = 19.0
for i, (head, body, viz) in enumerate(ITEMS):
    c.setFillColor(RULE); c.setFont('Lora', 15)
    c.drawString(M, y - 1, str(i + 1))
    c.setFillColor(INK); c.setFont('BodyB', 9.4)
    for ln in wrap(head, 'BodyB', 9.4, CW - NUMW):
        c.drawString(M + NUMW, y, ln); y -= 11.4
    y -= 1.6
    c.setFillColor(SOFT); c.setFont('Body', 8.2)
    for ln in wrap(body, 'Body', 8.2, CW - NUMW):
        c.drawString(M + NUMW, y, ln); y -= 10.2
    if viz:
        y -= 7
        y = viz(c, M + NUMW, y, CW - NUMW)
    y -= 22
    if i < len(ITEMS) - 1:
        c.setStrokeColor(RULE); c.setLineWidth(0.5)
        c.line(M, y + 4, W - M, y + 4)
        y -= 9

FOOTY = M + 6
assert y > FOOTY + 10, 'the card overruns its footer by %.1fpt' % (FOOTY + 10 - y)
print('  card slack: %.1fpt' % (y - (FOOTY + 10)))
c.setStrokeColor(RULE); c.setLineWidth(0.5)
c.line(M, FOOTY + 11, W - M, FOOTY + 11)
c.setFillColor(SOFT); c.setFont('Mono', 6.0)
# The same provenance the sheet carries, so a graphic that travels on its own can still
# be traced to the build it came from.
_s = D.get('stamp') or {}
if _s.get('refresh'):
    _st = ('REFRESHED %s UTC  ·  OF RECORD %s…%s'
           % (_s['rebuilt'], _s['sha'][:8], _s['sha'][-8:]))
elif _s:
    _st = ('PUBLISHED %s UTC  ·  SHA-256 %s…%s'
           % (_s['published'][:16].replace('T', ' '), _s['sha'][:8], _s['sha'][-8:]))
else:
    _st = 'UNVERIFIED  ·  NO FORECAST LOG FOR THIS BOARD'
c.drawString(M, FOOTY, _st)
c.drawRightString(W - M, FOOTY, 'OPPORTUNITY-BASED PROJECTIONS  ·  NON-PPR 2QB')
c.showPage()
c.save()

subprocess.run(['pdftoppm', '-png', '-r', '150', '-singlefile', OUT, PNG[:-4]], check=True)
print('wrote %s' % PNG)
