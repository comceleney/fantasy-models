"""Pull position eligibility out of a pasted League Rosters page.

The model carries MoneyPuck's single `position` per player. The host site
fills its 3C/3LW/3RW/6D/6UTIL slots on its own eligibility, which is
multi-position for about 15% of rostered players and disagrees with MoneyPuck
outright for about 10%. Read the wrong one and a roster looks a left wing short
when it is not, and then any warm body at that position appears to add several
category wins for filling a hole that does not exist.

In the paste each player block runs: slot, doubled name, name, optional status
(DTD / IR / O), NHL team code, eligibility, acquisition. So eligibility is the
line after the team code, and the player's name is a line or two above it.

Reads the team names from rosters.json, so it needs parse2.py to have run
first. Writes rosters.json["E"] = {team: {player: ["C", "RW"]}}, which
pr_new.py and scripts/marginal_add.py pick up automatically.

    python3 -I scripts/parse2.py rosters.txt
    python3 -I scripts/elig.py   rosters.txt
"""
import json, re, sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS

TEAMS = {'ANA','BOS','BUF','CAR','CBJ','CGY','CHI','COL','DAL','DET','EDM','FLA',
         'LA','LAK','MIN','MTL','NJ','NJD','NSH','NYI','NYR','OTT','PHI','PIT',
         'SEA','SJ','SJS','STL','TB','TBL','TOR','UTA','VAN','VGK','WPG','WSH','FA'}
SLOTS  = {'C','LW','RW','D','UTIL','G','Bench','IR'}
STATUS = {'DTD','IR','O','SUSP','OUT'}
POS_RE = re.compile(r'^(C|LW|RW|D|G)(,\s*(C|LW|RW|D|G))*$')

if len(sys.argv) < 2:
    raise SystemExit(__doc__.strip().splitlines()[-1].strip())
path = sys.argv[1]
lines = [re.sub(r'^\d+\t', '', l.strip()).strip()
         for l in open(path, encoding='utf-8')]

R = json.load(open(str(PATHS.ROSTERS)))
known = {p for pl in R['R'].values() for p in pl}

E, cur = {}, None
for i, l in enumerate(lines):
    if l in R['R']:
        cur = l; E.setdefault(cur, {}); continue
    if cur is None or l not in TEAMS:
        continue
    nxt = lines[i + 1] if i + 1 < len(lines) else ''
    if not POS_RE.match(nxt):
        continue
    nm = None
    for back in (1, 2, 3, 4):
        c = lines[i - back] if i - back >= 0 else ''
        if c in STATUS or c in TEAMS or c in SLOTS:
            continue
        if c in known:
            nm = c; break
        # the doubled line ("Cole PerfettiCole Perfetti") sits above the plain one
        half = len(c) // 2
        if len(c) % 2 == 0 and c[:half] == c[half:] and c[:half] in known:
            nm = c[:half]; break
    if nm:
        E[cur][nm] = [x.strip() for x in nxt.split(',')]

R['E'] = E
json.dump(R, open(str(PATHS.ROSTERS), 'w'))
tot = sum(len(v) for v in E.values())
print(f'eligibility for {tot} of {len(known)} rostered players across {len(E)} teams')
for t, v in E.items():
    miss = [p for p in R['R'][t] if p not in v]
    print(f'  {t:20s} {len(v):3d}' + (f'   missing: {", ".join(miss)}' if miss else ''))
if tot < len(known):
    print('\nA missing player keeps his MoneyPuck position, so the lineup builder '
          'may misplace him. Check the paste kept the eligibility line.')
