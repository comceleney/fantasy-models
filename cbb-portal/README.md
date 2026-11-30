# Portal evaluation model

Built for one job: recommend a specific transfer to a specific program, with numbers a staff will trust.

## Setup (once, then each March)

    CBBD_KEY="..." python3 pull_history.py          # ~30 API calls: all seasons since 2020-21
    python3 -I build.py                              # player-season table
    python3 -I -c "import impact as I, pandas as pd, pickle; d=pd.read_pickle('ps.pkl'); c=I.fit(d, sorted(d.season.unique())[:-1]); pickle.dump(c, open('impact_coef.pkl','wb')); I.apply(d, c).to_pickle('psi.pkl')"
    rm -f translate_model.pkl                        # refits on first use

## The email workflow

1. **Pick a program and find its need.**
   `python3 -I portal.py needs "Loyola Chicago" 2027 --departing "Name One;Name Two"`
   Minutes and box impact leaving by size band (guard / wing / big), and where the team ranks in its conference on shooting, turnovers, rebounding, rim protection.
2. **Find candidates translated to that program's level.**
   `python3 -I portal.py board "Loyola Chicago" 2027 --max-conf-net 5`
   Every player from conferences at or below that strength, projected at the destination: box impact, minutes share, every rate, percentile among the destination conference's rotation players. Filter to the size band the program is losing.
3. **Write it up.**
   `python3 -I portal.py player "Player Name" "Loyola Chicago" 2027 > writeup.md`
   One page for Substack (profile, projection table, career, eight most similar past transfers and what actually happened to them) plus an email draft: one player, their need, three or four numbers, one link.

Use the season label of the most recent COMPLETE season (2027 = 2026-27, ready after conference tournaments). Portal window: opens the day after the national title game and runs 15 days.

## Files

- `METHOD.md`: how it works and every validation number, written so you can quote it.
- `build.py`, `impact.py`, `translate.py`, `portal.py`, `pull_history.py`.
- Demo outputs from the 2025-26 season with DePaul as the destination: `board_DePaul_2026.csv`, `needs_DePaul_2026.md`, `onepager_Justin_Neely_to_DePaul.md` (Neely actually went to Colorado; the demo shows what the model said before the move).

## Compliance note

D-I basketball programs can only pay for scouting services approved by the NCAA's ECAG. Free recommendations are a different situation; ask a compliance office before charging anyone.
