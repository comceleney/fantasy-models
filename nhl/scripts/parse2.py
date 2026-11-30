import re, sys, json
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import paths as PATHS
lines=[l.strip() for l in open(sys.argv[1],encoding='utf-8',errors='replace').read().replace('\r','\n').split('\n')]
TEAMS=["Your Mom's Aho","Shortside Shpinky","Dirty Eddy","Lumi the Dog","Going in Drai",
       "Liam's Loud Team","mceleney","Josh's Finest Team","HOCKEY SCOTT","Upper Decky"]
TSET=set(TEAMS)
R={t:[] for t in TEAMS}; REC={}
cur=None
for i,l in enumerate(lines):
    if l in TSET:
        cur=l
        if i+1<len(lines) and re.fullmatch(r'\(\d+-\d+-\d+\)', lines[i+1]): REC[cur]=lines[i+1][1:-1]
        continue
    if cur is None or not l: continue
    # a doubled name line: "AbcAbc" where the next line is "Abc"
    if i+1<len(lines) and lines[i+1] and l in (lines[i+1]*2, lines[i+1]) and len(lines[i+1].split())>=2:
        nm = lines[i+1]
        if nm not in R[cur]: R[cur].append(nm)
tot=sum(len(v) for v in R.values())
for t in TEAMS: print(f"  {t:20s} {REC.get(t,'?'):8s} {len(R[t]):3d}")
print("total:", tot)
seen={}
for t,pl in R.items():
    for p in pl: seen.setdefault(p,[]).append(t)
dups={k:v for k,v in seen.items() if len(v)>1}
print("players on >1 roster:", dups if dups else "none")
json.dump({'R':R,'REC':REC}, open(str(PATHS.ROSTERS),'w'))
