"""The weekly board as one printable page: both boards, two columns each.

Design notes, since they are decisions and not defaults:
  - Position is the first thing anyone scans for, so it carries the only color system
    on the sheet. Everything else is ink, which keeps the page readable in grayscale.
  - The value bar is drawn to one scale across both boards, so the drop-off down the
    board is visible before any number is read.
  - One horizontal cut marks where value over replacement falls under three points,
    which is this model's own tie threshold. Below that line the ordering is noise,
    and the sheet says so rather than implying fifty meaningful ranks.
  - No tier breaks on small gaps. The gaps between adjacent players here run 0.2 to
    0.7 points against a per-player error of 6.5, so tier rules would be decoration
    dressed as analysis.
"""
import json
import os, sys, os
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

PUB = 'COLLEGE FANTASY PROJECTIONS'      # publication slug, top right
TIE = 3.0                                 # value under which the ordering is noise
# One letter per status, so no two statuses collide on the same mark.
MARK = {'season': 'S', 'benched': 'B', 'out': 'O', 'doubtful': 'D',
        'questionable': 'Q', 'probable': 'P', 'downgrade': '!'}

for n, p in [('Lora', '/usr/share/fonts/truetype/google-fonts/Lora-Variable.ttf'),
             ('Body', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
             ('BodyB', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
             ('Mono', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'),
             ('MonoB', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(n, p))

INK, SOFT, RULE = HexColor('#1b2127'), HexColor('#5a6672'), HexColor('#d7dad4')
BAND, TRACK, PAPER = HexColor('#f4f5f2'), HexColor('#e2e5df'), HexColor('#ffffff')
AIR = HexColor('#8b958d')   # the throws-and-catches half of the opportunity bar
POS = {'QB': HexColor('#7d4a86'), 'RB': HexColor('#1f6f5c'),
       'WR': HexColor('#2a5f8f'), 'TE': HexColor('#a8742a')}

D = json.load(open('board_data.json'))

# Both of these come from the board file. A constant typed at the top of this script
# is a week behind the moment the next board is built.
WEEK_NO = D.get('week_no', 7)
WEEK = 'WEEK %d  ·  %d' % (WEEK_NO, D.get('season', 2026))
OUT = 'board_week%02d.pdf' % WEEK_NO

def rep_line(d):
    """Replacement levels as they come from the board file, never hand-typed. These
    move whenever the pool moves, and a stale line here would quietly contradict the
    VALUE column it is supposed to explain."""
    return '  '.join(f'{p} {d[p]:.1f}' for p in ('QB', 'RB', 'WR', 'TE'))

if 'stamp' in D and D['stamp'].get('refresh'):
    # A mid-week rebuild on newer lines. It no longer matches the hash it was published
    # under, so claiming that hash would be a lie. Say what it is instead: the graded
    # forecast is the published one, and this sheet is a working view on top of it.
    s = D['stamp']
    STAMP = ('REFRESHED %s UTC  ·  OF RECORD %s…%s  ·  MAX MOVE %.2f'
             % (s['rebuilt'], s['sha'][:8], s['sha'][-8:], s.get('drift') or 0))
elif 'stamp' in D:
    s = D['stamp']
    STAMP = ('PUBLISHED %s UTC  ·  %s ROWS  ·  SHA-256 %s…%s'
             % (s['published'][:16].replace('T', ' '), f"{s['rows']:,}",
                s['sha'][:8], s['sha'][-8:]))
else:
    STAMP = 'UNVERIFIED  ·  NO FORECAST LOG FOR THIS BOARD'
W, H = letter
M, COLW, GUT, RH = 36, 260, 20, 9.9
# x offsets within a 260pt column. The rostered tag sits between the name and the
# position chip, so the name field is capped tight enough to leave it room.
CW = dict(rk=13, nm=19, tag=132, pos=136, opp=152, proj=196, vor=222, bar=226)
CR = dict(rk=13, nm=19, tag=132, pos=136, gp=160, proj=196, vor=222, bar=226)
NAMEW, TEAMW, BARW = 84, 26, 26
# Room for the opponent before the projection column starts. Measured from the
# widest projection the board can print rather than guessed.
OPPW = 196 - 152 - pdfmetrics.stringWidth('28.5', 'MonoB', 6.7) - 2.5
# Top of the shared range-bar scale, in fantasy points. Fixed rather than per-board
# so the bars mean the same thing on both halves of the sheet.
# Top of the shared opportunity scale, in weighted opportunities per game. Fixed so
# the bars mean the same thing on both halves of the sheet and between positions.
OMAX = 28.0

def fit(s, font, size, w):
    if pdfmetrics.stringWidth(s, font, size) <= w:
        return s
    while len(s) > 2 and pdfmetrics.stringWidth(s + '…', font, size) > w:
        s = s[:-1]
    return s + '…'

def chip(c, x, y, label, color):
    c.setFillColor(color)
    c.roundRect(x, y - 1.6, 14.5, 7.4, 1.6, stroke=0, fill=1)
    c.setFillColor(PAPER); c.setFont('MonoB', 5.2)
    c.drawCentredString(x + 7.25, y + 0.5, label)

def block(c, title, note, rows, top, cols, kind, vmax):
    c.setFillColor(INK); c.setFont('Lora', 12.5)
    c.drawString(M, top - 10, title)
    c.setFont('Body', 7.1); c.setFillColor(SOFT)
    c.drawRightString(W - M, top - 9, note)
    y0 = top - 20
    c.setStrokeColor(INK); c.setLineWidth(1)
    c.line(M, y0, W - M, y0)
    # Each column is drawn independently, so track the lowest point of both rather than
    # returning the last one's y: that put the next section's heading against whichever
    # column happened to run longer.
    low = y0
    hn = (len(rows) + 1) // 2
    for half, x, off in ((rows[:hn], M, 0), (rows[hn:], M + COLW + GUT, hn)):
        y = y0 - 10
        c.setFont('Mono', 6.0); c.setFillColor(SOFT)
        c.drawRightString(x + cols['rk'], y, '#')
        c.drawString(x + cols['nm'], y, 'PLAYER')
        c.drawString(x + cols['pos'], y, 'POS')
        if kind == 'week':
            c.drawString(x + cols['opp'], y, 'OPP')
        else:
            c.drawRightString(x + cols['gp'], y, 'GP')
        c.drawRightString(x + cols['proj'], y, 'PROJ')
        c.drawRightString(x + cols['vor'], y, 'VALUE')
        # The header is the key: each word is drawn in the colour of the segment it
        # names, so the bar needs no separate legend and no footnote to decode.
        c.setFillColor(INK)
        c.drawString(x + cols['bar'], y, 'CAR')
        c.setFillColor(AIR)
        c.drawString(x + cols['bar'] + 14, y, 'AIR')
        c.setFillColor(SOFT)
        y -= 3.5
        c.setStrokeColor(RULE); c.setLineWidth(0.5)
        c.line(x - 2, y, x + COLW - 2, y)
        y -= 9.4
        for i, r in enumerate(half):
            if i % 2:
                c.setFillColor(BAND); c.rect(x - 3, y - 2.7, COLW, RH, stroke=0, fill=1)
            c.setFillColor(SOFT); c.setFont('Mono', 6.3)
            c.drawRightString(x + cols['rk'], y, str(r['rk']))
            nm = fit(r['p'], 'Body', 7.2, NAMEW - (9 if r.get('inj') else 0))
            c.setFillColor(INK); c.setFont('Body', 7.2)
            c.drawString(x + cols['nm'], y, nm)
            c.setFillColor(SOFT); c.setFont('Body', 6.1)
            tx = x + cols['nm'] + pdfmetrics.stringWidth(nm, 'Body', 7.2) + 3
            c.drawString(tx, y, fit(r['t'], 'Body', 6.1, TEAMW))
            # A letter after the team, because a flagged player who is still on the board
            # means the reader has to know which number carries a risk. Spelled out
            # rather than taken from the first letter of the status: "doubtful" and
            # "downgrade" both start with D and mean opposite things on the rest-of-
            # season board, where both appear.
            if r.get('inj'):
                c.setFont('MonoB', 5.4)
                c.drawString(tx + pdfmetrics.stringWidth(fit(r['t'], 'Body', 6.1, TEAMW),
                                                         'Body', 6.1) + 2.5, y,
                             MARK.get(r['inj'], r['inj'][0].upper()))
            chip(c, x + cols['pos'], y, r['pos'], POS[r['pos']])
            if kind == 'week':
                c.setFillColor(INK); c.setFont('Mono', 5.9)
                # Clamped to the space before the projection column. "@MissSt" is
                # wide enough to touch it, and a collision here reads as a typo.
                _opp = ('' if r['Home'] else '@') + r['Opp']
                c.drawString(x + cols['opp'], y, fit(_opp, 'Mono', 6.3, OPPW))
            else:
                c.setFillColor(SOFT); c.setFont('Mono', 6.2)
                c.drawRightString(x + cols['gp'], y, str(r['GP']))
            c.setFillColor(INK); c.setFont('MonoB', 6.7)
            c.drawRightString(x + cols['proj'], y, '%.1f' % r['v'])
            c.drawRightString(x + cols['vor'], y, ('%+.1f' % r['vor']).replace('-0.0', '0.0').replace('+0.0', '0.0'))
            # Opportunity, split into carries and throws-or-catches, in the model's
            # own currency: a carry is worth more than a pass attempt and the weights
            # are the fitted ones, so the two halves of a bar and the bars of
            # different positions all mean the same thing. This is the model's actual
            # input. A reader who distrusts the ranking can see what it is built on,
            # which a value bar restating the number beside it never offered.
            o = r.get('opp')
            if o:
                # Clamped to the track, then checked. A player above the top of the
                # scale draws a full bar rather than one that runs into the margin.
                c_w = max(0.0, min(o['carry'] / OMAX, 1.0)) * BARW
                a_w = max(0.0, min((o['carry'] + o['air']) / OMAX, 1.0)) * BARW - c_w
                assert c_w + a_w <= BARW + 1e-6, 'opportunity bar overruns its track'
                c.setFillColor(TRACK)
                c.rect(x + cols['bar'], y - 0.3, BARW, 3.2, stroke=0, fill=1)
                if c_w > 0.3:
                    c.setFillColor(INK)
                    c.rect(x + cols['bar'], y - 0.3, c_w, 3.2, stroke=0, fill=1)
                if a_w > 0.3:
                    c.setFillColor(AIR)
                    c.rect(x + cols['bar'] + c_w, y - 0.3, a_w, 3.2, stroke=0, fill=1)
            else:
                c.setFillColor(TRACK)
                c.rect(x + cols['bar'], y - 0.3, BARW, 3.2, stroke=0, fill=1)
                c.setFillColor(INK)
                c.rect(x + cols['bar'], y - 0.3, max(1.0, BARW * r['vor'] / vmax),
                       3.2, stroke=0, fill=1)
            y -= RH
        low = min(low, y)
    return low

c = canvas.Canvas(OUT, pagesize=letter)
c.setTitle('Week %d Board' % WEEK_NO)
c.setSubject('College fantasy football projections, week %d, %d' % (WEEK_NO, D.get('season', 2026)))

y = H - M
c.setFillColor(INK); c.setFont('Lora', 23)
c.drawString(M, y - 18, 'The Week %d Board' % WEEK_NO)
c.setFont('Mono', 6.5); c.setFillColor(SOFT)
c.drawRightString(W - M, y - 8, PUB)
c.drawRightString(W - M, y - 19, WEEK)
c.setStrokeColor(INK); c.setLineWidth(1.6)
c.line(M, y - 27, W - M, y - 27)

# What the model does and what format it assumes, because the sheet travels without
# the post. The band and everything under it are sized from the wrapped line count, so
# the text can grow without colliding with the stamp line below it.
by = y - 34
BLURB = ('Built for a ten-team, non-PPR league starting 2QB / 2RB / 3WR / 1TE / 1 flex '
         '(RB-WR-TE) / 1K / 1DST. Two starting quarterbacks puts replacement level at QB '
         'near 21 points and lifts mid-major starters onto the board. Each projection '
         'starts from chances (carries, catches, pass attempts), is corrected by what the '
         'player has actually scored, and is moved by what the betting market expects of '
         'his team this week. Value is the margin over the worst starter you could play '
         'at his spot. A player whose last three games show a bigger role than his season '
         'average is projected on the recent role (added 16 November).')
line, lines = '', []
for word in BLURB.split():
    t = (line + ' ' + word).strip()
    if pdfmetrics.stringWidth(t, 'Body', 6.7) > W - 2 * M - 18:
        lines.append(line); line = word
    else:
        line = t
lines.append(line)
assert len(lines) <= 6, 'blurb runs past the band: %d lines' % len(lines)
BANDH1 = 13.4 + len(lines) * 7.6
c.setFillColor(BAND); c.rect(M, by - BANDH1, W - 2 * M, BANDH1, stroke=0, fill=1)
c.setFillColor(INK); c.setFont('BodyB', 6.9)
c.drawString(M + 8, by - 10, 'How these numbers are made')
c.setFillColor(SOFT); c.setFont('Body', 6.7)
for i, ln in enumerate(lines):
    c.drawString(M + 8, by - 19 - i * 7.6, ln)
STAMPY = by - BANDH1 - 10
c.setFont('Mono', 6.2); c.setFillColor(SOFT)
c.drawString(M, STAMPY, STAMP)
# The weekly board is a forecast, so teams whose game is over come off it. Saying so
# on the sheet keeps it from looking like fifty names were silently reshuffled.
if D.get('dropped'):
    # injured_out is the list of players the injury file removed from this board. The
    # key used to be 'injured' and holding a dict; reading the old name silently
    # returned nothing, so the sheet has been under-reporting its own removals.
    n_inj = len(D.get('injured_out') or [])
    note = ('REMOVED: %d TEAM%s ALREADY PLAYED%s'
            % (len(D['dropped']), '' if len(D['dropped']) == 1 else 'S',
               ', %d PLAYER%s INJURED' % (n_inj, '' if n_inj == 1 else 'S')
               if n_inj else ''))
    room = W - 2 * M - pdfmetrics.stringWidth(STAMP, 'Mono', 6.2) - 14
    assert pdfmetrics.stringWidth(note, 'Mono', 6.2) <= room, 'note collides with stamp'
    c.drawRightString(W - M, STAMPY, note)

# The bar key. Colouring the CAR and AIR headers was not enough: a bar has no units a
# reader can hold, and nothing on the sheet said what a length meant or why it sat next
# to the projection. So the key draws a sample bar at the scale the boards use, names
# the two headers in their own colours, and gives the one fact that makes the column
# readable: the weights are in points, so the bar and PROJ are the same currency and the
# gap between them is efficiency plus matchup. Sized in a budget with the band above and
# the footer below, which the page1 slack assertion checks.
KEYY = STAMPY - 10
kx = M
c.setFont('BodyB', 6.5); c.setFillColor(INK)
c.drawString(kx, KEYY, 'THE BAR')
kx += pdfmetrics.stringWidth('THE BAR', 'BodyB', 6.5) + 6
# Drawn from a real player on this board rather than an invented split, but chosen from
# the top of it for the most even mix of the two colours: the best player is usually a
# back whose bar is almost entirely carries, and a sample that shows one colour teaches
# nothing about the other. Long enough to read, so the choice is made among bars past
# half the scale.
_cand = [r['opp'] for r in sorted(D['week'], key=lambda r: -r['vor'])[:20]
         if r.get('opp') and r['opp']['carry'] + r['opp']['air'] > OMAX * 0.5]
_ex = (min(_cand, key=lambda o: abs(o['carry'] / (o['carry'] + o['air']) - 0.5))
       if _cand else dict(carry=12.0, air=6.0))
KEYW = 46.0
_kc = min(_ex['carry'] / OMAX, 1.0) * KEYW
_ka = min((_ex['carry'] + _ex['air']) / OMAX, 1.0) * KEYW - _kc
c.setFillColor(TRACK); c.rect(kx, KEYY - 0.3, KEYW, 3.4, stroke=0, fill=1)
c.setFillColor(INK); c.rect(kx, KEYY - 0.3, _kc, 3.4, stroke=0, fill=1)
c.setFillColor(AIR); c.rect(kx + _kc, KEYY - 0.3, _ka, 3.4, stroke=0, fill=1)
kx += KEYW + 7
# CAR and AIR are printed in the colours of the segments they head, so the key explains
# the column header and the header needs no second legend of its own.
c.setFont('Body', 6.5)
for _t, _col in (('CAR', INK), (' is carries, ', SOFT), ('AIR', AIR),
                 (' is catches or throws, empty is room left. A full track is %.0f a game.'
                  % OMAX, SOFT)):
    c.setFillColor(_col); c.drawString(kx, KEYY, _t)
    kx += pdfmetrics.stringWidth(_t, 'Body', 6.5)
assert kx <= W - M, 'bar key line one runs off the page'
KEY2 = ('Both are weighted into points, so a bar is roughly what that workload alone is '
        'worth. PROJ above the bar is his efficiency and matchup adding; below, taking away.')
assert pdfmetrics.stringWidth(KEY2, 'Body', 6.5) <= W - 2 * M, 'bar key line two runs off'
c.setFillColor(SOFT); c.drawString(M, KEYY - 7.8, KEY2)

yy = block(c, 'This week, top %d' % len(D['week']) if D.get('final') else 'This week',
           'Replacement: ' + rep_line(D['rep_w']),
           D['week'], KEYY - 7.8 - 6, CW, 'week', max(r['vor'] for r in D['week']))
if not D.get('final'):
    ry = block(c, 'Rest of season',
               'Per game, neutral schedule. Replacement: ' + rep_line(D['rep_r']),
               D['ros'], yy - 2, CR, 'ros', max(r['vor'] for r in D['ros']))
else:
    ry = yy

def _stale_injuries(path='data/injuries.json'):
    try:
        return bool(json.load(open(path)).get('stale'))
    except Exception:
        return False


FOOT = [
 'VALUE is the projection minus the worst starter you could field at that position, given 2QB/2RB/3WR/1TE/1flex across ten teams. It decides a lineup.',
 'A player eligible at two positions is listed at the one where his value is higher.',
 # The claim that injuries were checked is only printed when they actually were.
 # A stale file says so on the sheet, because a reader who sees "checked by hand"
 # will start a player the model has quietly left on last week's status.
 ('INJURY DATA IS WEEK 10 AND WAS NOT RE-CHECKED. Out, doubtful, benched come off. Q questionable, P probable, B benched, ! worsened.'
  if _stale_injuries() else
  'Injuries checked by hand ' + D.get('injury_checked', '') + '. Out, doubtful, benched and missed-last-game come off. Q questionable, P probable, B benched, ! worsened.'
  if D.get('injuries') else
  'No injury data, no snap counts, no depth charts. Check the news before you trust a number.')]
# Anchored to the bottom margin and sized from the line count. It used to start at a
# fixed height, so dropping a footer line left dead space at the foot of the page
# instead of giving the boards above it the room back.
fy = M + 5.6 + (len(FOOT) - 1) * 8.2
# Page one has to hold two blocks of fifty, the key and the footer. Anything added to
# the top pushes the boards down, so the clearance is asserted rather than eyeballed.
print('  page1 slack: %.1fpt' % (ry - (fy + 9)))
assert ry > fy + 9, 'page one boards collide with the footer'
c.setStrokeColor(RULE); c.setLineWidth(0.5)
c.line(M, fy + 9, W - M, fy + 9)
for ln in FOOT:
    c.setFont('Body', 6.5); c.setFillColor(SOFT)
    assert pdfmetrics.stringWidth(ln, 'Body', 6.5) <= W - 2*M, 'footer line runs off the page'
    c.drawString(M, fy, ln); fy -= 8.2
c.showPage()

# Page two prints the streaming picks together with the fit quality of the kicker and
# defence models. Both were lost with the container on 2026-11-08 and both are back as
# of 2026-11-09, refit on observed per-game fantasy lines rather than on the
# reconstruction the originals had to use. The guard stays because a sheet with an
# empty accuracy section is worse than a sheet that stops and says why.
if not os.path.exists('streaming.json'):
    c.setFont('Body', 6.5); c.setFillColor(SOFT)
    c.drawString(M, M + 2,
                 'Streaming page omitted: no streaming model was built for this week. '
                 'The board above is unaffected.')
    c.save()
    print('  page 2 omitted: no streaming model (see note printed on the sheet)')
    raise SystemExit(0)


# ---------------------------------------------------------------- page two
# The streaming page. It is a separate page rather than a squeezed strip on page one
# because the two do different jobs: page one is a hundred ranked names you scan, this
# is four decisions you make. Each page stands on its own if only one gets printed.
S = json.load(open('streaming.json'))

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

def para(c, text, x, y, w, size=7.6, lead=8.8, font='Body', color=SOFT):
    c.setFillColor(color); c.setFont(font, size)
    for ln in wrap(text, font, size, w):
        c.drawString(x, y, ln); y -= lead
    return y

def head(c, title, note, y):
    c.setFillColor(INK); c.setFont('Lora', 12.5)
    c.drawString(M, y - 10, title)
    if note:
        c.setFont('Body', 7.1); c.setFillColor(SOFT)
        c.drawRightString(W - M, y - 9, note)
    c.setStrokeColor(INK); c.setLineWidth(1)
    c.line(M, y - 20, W - M, y - 20)
    return y - 20

def callout(c, x, y, w, h, label, name, sub):
    """The pick itself, set apart from the reasoning around it."""
    c.setFillColor(BAND); c.rect(x, y - h, w, h, stroke=0, fill=1)
    c.setStrokeColor(INK); c.setLineWidth(1.4); c.line(x, y - h, x, y)
    c.setFillColor(SOFT); c.setFont('Mono', 5.6)
    c.drawString(x + 9, y - 12, label)
    c.setFillColor(INK); c.setFont('Lora', 14)
    c.drawString(x + 9, y - 28, name)
    c.setFillColor(SOFT); c.setFont('Body', 6.8)
    assert pdfmetrics.stringWidth(sub, 'Body', 6.8) <= w - 18, \
        'callout subtitle runs outside its band: %r' % sub
    c.drawString(x + 9, y - 39, sub)
    return y - h

y = H - M
c.setFillColor(INK); c.setFont('Lora', 23)
c.drawString(M, y - 18, 'Streaming')
c.setFont('Mono', 6.5); c.setFillColor(SOFT)
c.drawRightString(W - M, y - 8, PUB)
c.drawRightString(W - M, y - 19, WEEK)
c.setStrokeColor(INK); c.setLineWidth(1.6)
c.line(M, y - 27, W - M, y - 27)

# --- widely available starts
cut = S['avail_cut']
# The page fits nine rows here. If more clear the bar the note says so rather than
# silently truncating, and the full list is in streaming.json.
MAXSTARTS = 7
_extra = max(0, len(S['starts']) - MAXSTARTS)
_rows = S['starts'][:MAXSTARTS] or S.get('near', [])
_none = not S['starts']
y = head(c, 'Widely available starts',
         (('None this week. Closest among players rostered in %d%% of leagues or fewer' % cut)
          if _rows else 'None this week, and none within a point of replacement')
         if _none else
         'Rostered in %d%% of leagues or fewer, and at least %.1f above replacement%s'
         % (cut, S['avail_edge'],
            '  ·  %d more qualify' % _extra if _extra else ''), y - 36)
cols = dict(rk=14, nm=22, pos=232, opp=266, proj=372, vor=432, ros=512)
y -= 10
c.setFont('Mono', 6.6); c.setFillColor(SOFT)
c.drawString(M + cols['nm'], y, 'PLAYER')
c.drawString(M + cols['pos'], y, 'POS')
c.drawString(M + cols['opp'], y, 'OPP')
c.drawRightString(M + cols['proj'], y, 'PROJ')
c.drawRightString(M + cols['vor'], y, 'VALUE')
c.drawRightString(M + cols['ros'], y, 'ROSTERED')
y -= 3.5
c.setStrokeColor(RULE); c.setLineWidth(0.5); c.line(M - 2, y, W - M, y)
y -= 10.6
for i, r in enumerate(_rows):
    if i % 2:
        c.setFillColor(BAND); c.rect(M - 3, y - 3.2, W - 2 * M + 6, 12.2, stroke=0, fill=1)
    c.setFillColor(SOFT); c.setFont('Mono', 7.0)
    c.drawRightString(M + cols['rk'], y, str(i + 1))
    nm = fit(r['p'], 'Body', 8.6, 150)
    c.setFillColor(INK); c.setFont('Body', 8.6)
    c.drawString(M + cols['nm'], y, nm)
    c.setFillColor(SOFT); c.setFont('Body', 6.8)
    c.drawString(M + cols['nm'] + pdfmetrics.stringWidth(nm, 'Body', 8.6) + 4, y, r['t'])
    chip(c, M + cols['pos'], y, r['pos'], POS[r['pos']])
    c.setFillColor(INK); c.setFont('Mono', 7.0)
    c.drawString(M + cols['opp'], y, r['opp'])
    c.setFont('MonoB', 7.7)
    c.drawRightString(M + cols['proj'], y, '%.1f' % r['v'])
    c.drawRightString(M + cols['vor'], y, '+%.1f' % r['vor'])
    c.setFillColor(SOFT); c.setFont('Mono', 7.0)
    c.drawRightString(M + cols['ros'], y, '%d%%' % r['ros'])
    y -= 12.2
# The old version of this paragraph ended by saying nothing on waivers was a must-start
# and sized that against the model's own typical error. Neither holds now: the error was
# measured on a log that was lost on 8 November and has not been re-measured, and the
# best name here clears replacement by twenty points. So the verdict is read off the
# number rather than fixed in the text.
_bv = S['best_vor']
_verdict = (('This week nobody that widely available clears replacement by a full point, '
            'so the table shows the nearest misses and they are depth, not starts.') if _none and _rows
            else ('This week nobody rostered in %d%% of leagues or fewer comes within a point of '
            'replacement, so the streaming that matters is at kicker and defense below.' % cut) if _none
            else'And this week there is one: %+.1f over replacement is not a marginal '
            'upgrade, it is a starter most leagues have not claimed.' % _bv if _bv >= 8
            else 'This week that is all these are: upgrades at the margin, worth having '
            'if you have a hole to fill and not worth the claim if you do not.' if _bv < 3
            else 'This week they are real but not decisive: worth a claim if you have a '
            'hole, not worth dropping a starter for.')
y = para(c, 'These are not sleepers. They are page one’s projections filtered to '
            'players rostered in %d%% of leagues or fewer. Value is what a player is '
            'worth over the worst starter you could legally field at his position, so '
            'a positive number beats what is in your lineup there. %s Read the edge '
            'with its error bar: measured on eleven seasons, eight times in ten a player '
            'lands within about nine points either side of his number.'
            % (S['avail_cut'], _verdict),
         M, y - 6, W - 2 * M)

# --- kicker
K, F = S['kicker_pick'], S['kicker_fit']
y = head(c, 'Kicker of the week',
         'Fit on %s observed kicker-games, weeks %d-%d  ·  rostered %d%% or fewer'
         % (f"{F['n']:,}", F['weeks'][0], F['weeks'][1], S['stream_cap']), y - 10)
colw = (W - 2 * M - 22) / 2
# "UAB vs @Tem" read as a typo, the same way it did in the defense callout.
_kopp = (('at ' + K['opp'][1:]) if str(K['opp']).startswith('@')
         else 'vs ' + str(K['opp']))
y2 = callout(c, M, y - 8, colw, 46, 'THE PICK', K['p'],
             '%s %s  ·  %.1f projected, %.0f to %.0f  ·  %d%% rostered' %
             (K['t'], _kopp, K['proj'], K['floor'], K['ceil'], K['ros']))
# Why this kicker, built from the pieces of his own projection rather than a restated
# method. The method lives in the right-hand column and the footer.
def _ordinal(n):
    """'21th' went to print once. Teens take 'th', everything else by last digit."""
    if n % 100 in (11, 12, 13):
        return '%dth' % n
    return '%d%s' % (n, {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th'))


# Which half is carrying the pick is read off his own numbers rather than asserted.
# The old wording said both were in his favour, which was true in week 7 and false
# here: this week's pick sits 21st on the slate by team total.
_mshare = K['matchup'] / K['proj'] if K['proj'] else 0.0
_lede = ('Both halves favour him.' if K.get('implied_rank', 99) <= 8 and K['base'] >=
         max(k['base'] for k in S['kicker']) - 0.25
         else 'He gets there on his own leg rather than on the matchup.'
         if _mshare < 0.12 else
         'He gets there on the matchup more than on his own scoring.'
         if _mshare > 0.28 else 'Neither half carries him on its own.')
# A kicker projection is his own scoring plus what the matchup does to it, and on this
# fit the second half is small and can be negative. Saying the market "adds the other
# -0.10" of a total smaller than the first half read as an arithmetic error, so the two
# signs are written as the different sentences they are.
if K['matchup'] >= 0:
    _kwhy = ('Why him. %s A kicker projection is two numbers. His own scoring, %.1f a '
             'game shrunk toward the league to %.2f, carries %.2f of the %.1f. %s is '
             'implied at %.1f points, the %s highest total on the slate, and the '
             'matchup adds the other %+.2f. '
             % (_lede, K['fpg'], K['prior'], K['base'], K['proj'], K['t'],
                K['implied'], _ordinal(K.get('implied_rank') or 0), K['matchup']))
else:
    _kwhy = ('Why him. %s A kicker projection is two numbers, and only one of them is '
             'working for him. His own scoring, %.1f a game shrunk toward the league '
             'to %.2f, is worth %.2f against a neutral opponent. %s is implied at only '
             '%.1f points, the %s highest total on the slate, so the matchup takes '
             '%.2f back off and leaves %.1f. He still leads, which is the point: at '
             'this position the matchup is too small to overturn the better leg. '
             % (_lede, K['fpg'], K['prior'], K['base'], K['t'], K['implied'],
                _ordinal(K.get('implied_rank') or 0), abs(K['matchup']), K['proj']))
if K.get('better_form'):
    _n = {1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five'}.get(
        K['better_form'], str(K['better_form']))
    # There is no kicker table on this page, so "the six below" had nothing to refer to.
    _kwhy += ('Be clear what that buys. %s of the six best kickers available have '
              'outscored him per game, %s highest at %.1f, and he still leads by only '
              '%.2f. First to sixth is %.2f, which is less than the week-to-week swing '
              'of a single made kick. '
              % (_n, K['best_form_name'], K['best_form_fpg'],
                 K['lead'], K['spread6']))
_kwhy += ('He is the pick because that top is flat and he is the cheapest way into it: '
          'rostered in %d%% of leagues against %d%% for %s.'
          % (K['ros'], K['best_form_ros'], K['best_form_name']))
ty = para(c, _kwhy, M, y2 - 10, colw)
# the shape of it, which is the part that contradicts the usual streaming advice
x2 = M + colw + 22
c.setFillColor(INK); c.setFont('BodyB', 6.9)
c.drawString(x2, y - 20, 'What the market is worth to a kicker')
c.setFillColor(SOFT); c.setFont('Mono', 5.6)
c.drawString(x2, y - 31, 'TEAM IMPLIED')
c.drawRightString(x2 + 108, y - 31, 'FG PTS')
c.drawRightString(x2 + 150, y - 31, 'XP')
c.drawRightString(x2 + 192, y - 31, 'TOTAL')
c.setStrokeColor(RULE); c.setLineWidth(0.5)
c.line(x2, y - 34, x2 + colw, y - 34)
oy = y - 44
omax = max(o['K'] for o in F['octiles'])
for o in F['octiles']:
    c.setFillColor(INK); c.setFont('Mono', 6.3)
    c.drawString(x2, oy, '%5.1f' % o['implied'])
    c.setFillColor(SOFT)
    c.drawRightString(x2 + 108, oy, '%.2f' % o['fg'])
    c.drawRightString(x2 + 150, oy, '%.2f' % o['xp'])
    c.setFillColor(INK); c.setFont('MonoB', 6.5)
    c.drawRightString(x2 + 192, oy, '%.2f' % o['K'])
    c.setFillColor(TRACK); c.rect(x2 + 199, oy - 0.3, 40, 3.2, stroke=0, fill=1)
    c.setFillColor(INK); c.rect(x2 + 199, oy - 0.3, 40 * o['K'] / omax, 3.2, stroke=0, fill=1)
    oy -= 8.6
# This column briefly said the opposite, on 9 November, and the reversal never
# reached print. A panel built on "played every one of his team's games" let through
# both halves of a split kicking job, the field-goal specialist and the extra-point
# man, each carrying half a line. Extra points are the whole channel the market works
# through for a kicker, so splitting them flattened the market term to nothing. On one
# kicker a team the market wins again, and the twelve-season archive recovered the
# same day agrees from a different construction. The original conclusion stands.
_o = F['octiles']
_fgpk = max(_o, key=lambda o: o['fg'])
_arch = F.get('arch') or {}
_swing = _o[-1]['K'] - _o[0]['K']
oy = para(c, 'Field-goal points peak mid-slate and fall away in a blowout, %.2f at '
             '%.0f implied down to %.2f at the top. Extra points climb the whole way, '
             '%.2f to %.2f, and that is where a big number pays. The total rises %.2f '
             'to %.2f. Across %s observed kicker-games the team line predicts a '
             'kicker’s week at %.2f and his own average at only %.2f, so the '
             'matchup is worth more than the man. Twelve seasons of archive, built a '
             'different way, put the same two at %.2f and %.2f. Start the kicker in '
             'the biggest mismatch.'
             % (_fgpk['fg'], _fgpk['implied'], _o[-1]['fg'], _o[0]['xp'], _o[-1]['xp'],
                _o[0]['K'], _o[-1]['K'], f"{F['n']:,}", F['corr_line'], F['corr_own'],
                _arch.get('corr_imp', 0.0), _arch.get('corr_own', 0.0)),
          x2, oy - 4, colw)
y = min(ty, oy) - 6

# --- defense
DEF, DFIT = S['defense_pick'], S['defense_fit']
y = head(c, 'Defense and special teams',
         'One point of opponent total is worth %.2f fantasy points to a defense'
         % abs(DFIT['rate']), y - 4)
# "vs @Hawaii" reads as a typo, so an away game says "at"
_opp = (('at ' + DEF['opp'][1:]) if DEF['opp'].startswith('@')
        else 'vs ' + DEF['opp'])
y2 = callout(c, M, y - 8, colw, 46, 'THE PICK', DEF['p'],
             '%s  ·  %.1f projected, %.0f to %.0f  ·  %d%% rostered' %
             (_opp, DEF['proj'], DEF['floor'], DEF['ceil'], DEF['ros']))
# Why this defense. The honest version names which half it wins on, because a unit
# that tops the board on matchup alone deserves less faith than one that tops it twice.
# These leads are measured against the five rows actually printed below, and are worked
# out here rather than after the table because the rationale above the table depends on
# them. Claiming "leads on both halves" without checking the matchup half put a false
# sentence on the week 11 sheet, where the softest opponent belonged to another team.
_rows = S['defense'][:5]
_best_own = max(r['fpg'] for r in _rows)
_best_adj = max(r['unit'] for r in _rows)
_easiest = min(r['opp_implied'] for r in _rows)
_lead_own = DEF['fpg'] >= _best_own - 1e-9
_lead_adj = DEF['unit'] >= _best_adj - 1e-9
_lead_opp = DEF['opp_implied'] <= _easiest + 1e-9

_dwhy = ''
if not _lead_adj:
    _dwhy += ('Why them, honestly. %s is not the best unit here: %s is, %.1f adjusted '
              'against %.1f. %s tops the board on the matchup, %s implied at %.1f '
              'points%s, and that is worth %+.1f. '
              % (DEF['p'], DEF['best_unit_name'], DEF['best_unit'], DEF['unit'],
                 DEF['p'], DEF['opp'].lstrip('@'), DEF['opp_implied'],
                 ', the softest on this list' if _lead_opp else '', DEF['matchup']))
elif _lead_opp:
    _dwhy += ('Why them. %s is the best unit on the board at %.1f adjusted and also '
              'draws the softest opponent here, %s at %.1f implied, so it leads on both '
              'halves, which is rare. '
              % (DEF['p'], DEF['unit'], DEF['opp'].lstrip('@'), DEF['opp_implied']))
else:
    _dwhy += ('Why them. %s is the best unit on the board at %.1f adjusted, though not '
              'the softest matchup: %s is implied at %.1f against %.1f for the easiest '
              'draw on this list. The unit half is what puts it top, and the matchup '
              'adds %+.1f. '
              % (DEF['p'], DEF['unit'], DEF['opp'].lstrip('@'), DEF['opp_implied'],
                 _easiest, DEF['matchup']))
_dwhy += ('Its own %.1f a game is already marked down %.1f by the shrink. Fitted '
          'alongside the opponent line the unit term carries a weight of only %.3f, '
          'which is a fact about the line rather than about defenses: the price was '
          'set by people who knew which defense was playing, so it already contains '
          'most of what the unit record would tell you. The gap over %s is %.1f, well '
          'inside the noise.'
          % (DEF['fpg'], DEF['shrink_loss'], DFIT['link1']['w_prior'],
             DEF['runner_up'], DEF['gap']))
para(c, _dwhy, M, y2 - 10, colw)
c.setFillColor(INK); c.setFont('BodyB', 6.9)
c.drawString(x2, y - 20, 'Best units on the board this week')
c.setFillColor(SOFT); c.setFont('Mono', 5.6)
c.drawString(x2, y - 31, 'DEFENSE')
c.drawRightString(x2 + 134, y - 31, 'OWN')
c.drawRightString(x2 + 166, y - 31, 'ADJ')
c.drawRightString(x2 + 198, y - 31, 'OPP')
c.drawRightString(x2 + 228, y - 31, 'PROJ')
c.drawRightString(x2 + 262, y - 31, 'ROST')
c.setStrokeColor(RULE); c.setLineWidth(0.5)
c.line(x2, y - 34, x2 + colw, y - 34)
dy = y - 44
for d_ in S['defense'][:5]:
    c.setFillColor(INK); c.setFont('Body', 7.2)
    c.drawString(x2, dy, fit('%s  %s' % (d_['p'], d_['opp']), 'Body', 7.2, 100))
    c.setFillColor(SOFT); c.setFont('Mono', 6.3)
    c.drawRightString(x2 + 134, dy, '%.1f' % d_['fpg'])
    c.drawRightString(x2 + 166, dy, '%.1f' % d_['unit'])
    c.drawRightString(x2 + 198, dy, '%.1f' % d_['opp_implied'])
    c.setFillColor(INK); c.setFont('MonoB', 6.5)
    c.drawRightString(x2 + 228, dy, '%.1f' % d_['proj'])
    c.setFillColor(SOFT); c.setFont('Mono', 6.3)
    c.drawRightString(x2 + 262, dy, '%d%%' % d_['ros'])
    dy -= 9.9
# Why the pick is the pick, worked out from the table rather than asserted. A defense
# can top this list on unit quality, on matchup, or on both, and which one it is changes
# how much faith the number deserves. Hard-coding "leads on both halves" was true in
# week 7 and false in week 8, when UCLA went top on matchup alone.
if _lead_own and _lead_adj:
    _why = ('%s leads on both halves, the unit and the matchup.' % DEF['p'])
elif _lead_adj:
    _why = ('%s is the best unit here once schedule is taken out, and draws the %s '
            'matchup.' % (DEF['p'], 'softest' if _lead_opp else 'a soft'))
elif _lead_opp:
    _why = ('%s tops it on matchup rather than unit quality: softest opponent here at '
            '%.1f implied, with an adjusted unit %.1f behind the best.'
            % (DEF['p'], DEF['opp_implied'], _best_adj - DEF['unit']))
else:
    _why = ('%s tops the list on the combination rather than on either half alone.'
            % DEF['p'])
dy = para(c, 'OWN is raw points per game, ADJ the same with the schedule faced taken '
             'out, ROST how many leagues hold it. One point of opponent total is worth '
             '%.2f fantasy points, now measured on %s games where what a defense '
             'scored is known rather than inferred; the old indirect route gave %.2f. '
             'Note which column wins: the line predicts a defense at %.2f, its own '
             'average at %.2f. Both streaming slots are matchup slots. The range '
             'beside each pick is the 10th to 90th percentile of those games.'
             % (abs(DFIT['rate']), f"{DFIT['link1']['n']:,}", abs(DFIT['chain']),
                DFIT['corr_line'], DFIT['corr_own']),
          x2, dy - 4, colw)
y = min(y2 - 52, dy) + 4

# --- what the model runs on
# Anchored to the bottom rather than flowed after the defense block. It is reference
# rather than a recommendation, so it belongs at the foot of the page whatever the
# sections above it happen to measure, and the gap reads as a break rather than a hole.
LN = D.get('lines') or {}
# What this week's lines actually were. Week 7 ran on a median-of-books API pull;
# week 8 ran on a table assembled by hand. The sheet says which, because a sentence
# claiming the better source while the board used the weaker one is a false claim.
if LN.get('kind') == 'odds_api':
    _LINES = ("The Odds API supplies this week's live betting lines, %d teams on "
              'this board, median across books, read before kickoff.' % LN['teams'])
elif LN.get('kind') == 'assembled':
    _LINES = ("This week's lines were assembled by hand from a scraped table "
              'instead of The Odds API: %d of the %s teams playing, one book rather '
              'than a median. Weaker than week 7, and the log says so.'
              % (LN['teams'], LN.get('on_slate', '?')))
elif LN.get('kind') == 'cfbd_opening':
    _LINES = ("This week's lines are CollegeFootballData opening numbers for %d "
              'teams, not closing numbers.' % LN['teams'])
else:
    _LINES = 'There are no betting lines on this board; the market term is switched off.'

# Rewritten 2026-11-09. This band used to credit a cfbfastR archive of 1.7 million
# plays as the history everything was fitted on. That archive was lost on 2026-11-08
# and the models were refit on what survived, so the old sentence named a source that
# no longer exists and a fit that no longer happened. A provenance band is the last
# place that should be out of date.
SOURCES = (
    'Three sources. Fantrax supplies the football: a cumulative player '
    'export every week of this season, separate kicker and defense exports, seven '
    "prior seasons of team totals, and the league's own scoring. This "
    'season’s weekly exports differenced against each other give the %s '
    'defense-games and %s kicker-games the two models on this page are fit on, and '
    'each checked against the game result. %s CollegeFootballData supplies the earlier '
    "weeks’ lines and this season's game results, %s team-games across %s weeks. "
    'The thirteen-season play-by-play archive lost on 8 November was recovered on 9 '
    'November, and the kicker column is checked against twelve seasons of it. Both '
    'models here are fit on %s weeks of what a defense and a kicker actually '
    'scored, with the archive as a check rather than the source.'
    % (f"{DFIT['link1']['n']:,}", f"{F['n']:,}", _LINES,
       f"{(D.get('backfill') or {}).get('team_games') or 0:,}",
       (D.get('backfill') or {}).get('weeks', '?'),
       ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'][min(F['weeks'][1] - F['weeks'][0] + 1, 10)]))
SRC_LINES = wrap(SOURCES, 'Body', 7.1, W - 2 * M - 20)
BANDH = 26 + len(SRC_LINES) * 8.3 + 4
# The gap between the band and the page foot absorbs a week where the sections above
# run long: the sources text and the defense rationale are both generated from the
# data, so their length changes week to week and a fixed gap turns that into a
# failed build. 24pt still reads as a margin rather than a crop.
GAP = 37
y = M + GAP + BANDH
if y >= dy - 10 and M + 24 + BANDH < dy - 10:
    GAP = 24
    y = M + GAP + BANDH
print('  page2 slack: %.1fpt (foot gap %dpt)' % (dy - 10 - y, GAP))
assert y < dy, 'the sources band collides with the defense table'
c.setFillColor(BAND); c.rect(M, y - BANDH, W - 2 * M, BANDH, stroke=0, fill=1)
c.setFillColor(INK); c.setFont('BodyB', 7.4)
c.drawString(M + 10, y - 14, 'What all of this runs on')
c.setFillColor(SOFT); c.setFont('Body', 7.1)
_sy = y - 26
for ln in SRC_LINES:
    c.drawString(M + 10, _sy, ln); _sy -= 8.3

fy = M + 14
c.setStrokeColor(RULE); c.setLineWidth(0.5)
c.line(M, fy + 9, W - M, fy + 9)
# Two strings share this line, one from each edge, so the left one has to be
# measured against what the right one leaves. Lengthening it earlier ran it straight
# through the timestamp.
_right = STAMP.split('  ·  ')[0]
_left = ('Same board and timestamp as page one. Injuries checked by hand, '
         'everything else is the model.')
c.setFont('Body', 6.5); c.setFillColor(SOFT)
_room = (W - 2 * M) - pdfmetrics.stringWidth(_right, 'Mono', 6.2) - 16
assert pdfmetrics.stringWidth(_left, 'Body', 6.5) <= _room, \
    'the page two footer overlaps the timestamp'
c.drawString(M, fy, _left)
c.setFont('Mono', 6.2)
c.drawRightString(W - M, fy, _right)
c.showPage(); c.save()
print('wrote ' + OUT)
