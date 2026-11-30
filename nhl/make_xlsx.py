import pandas as pd, numpy as np, os
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # python3 -I drops it
import paths as PATHS
F='Arial'
HDR=PatternFill('solid',fgColor='1F3864'); HF=Font(name=F,bold=True,color='FFFFFF',size=10)
T1=Font(name=F,bold=True,size=14,color='1F3864'); SUB=Font(name=F,size=10,color='595959')
B=Font(name=F,bold=True,size=10); N=Font(name=F,size=10)
THIN=Border(*[Side(style='thin',color='D9D9D9')]*4)
POS={'C':'DDEBF7','L':'E2EFDA','R':'FCE4D6','D':'FFF2CC','G':'EDEDED'}
TIER={'Tier 1':'C6EFCE','Tier 2':'D9EAD3','Tier 3':'E2EFDA','Tier 4':'FFF2CC',
      'Tier 5':'FFF2CC','Tier 6':'FCE4D6','Tier 7':'F8CBAD','Tier 8':'FFC7CE'}
LABEL={'points':'Points only','points_peripherals':'Points + peripherals',
       'categories_standard':'Categories (standard 6+3)','categories_deep':'Categories (deep 8+3)'}
DESC={'points':'Goals and assists only. The most common dynasty format.',
 'points_peripherals':'Goals, assists, power play points, shots, hits, blocks. Banger leagues.',
 'categories_standard':'G, A, PPP, SOG, HIT, BLK / W, GAA, SV%. Yahoo roto default.',
 'categories_deep':'Adds faceoff wins and ice time, 12 forwards and 5 D. Deep most-categories leagues.'}
wb=Workbook()
ws=wb.active; ws.title='Read me'
ws['A1']='Dynasty Value Model'; ws['A1'].font=T1
ws['A2']='Projected, not polled. Built 2026-11-10. Calibrated on 2.08M shots (2007-2025), 16,995 player-seasons (2008-2026) and 8,855 player-games from 2026-27.'
ws['A2'].font=SUB; ws.sheet_view.showGridLines=False
rows=[('',''),
('What this is','A projection model, not a consensus ranking. It never looks at anyone else\'s list. Every number traces to shot-level data, so when it disagrees with the consensus there is something specific to argue about.'),
('How a player is valued','Project a full per-82 stat line, score that line under a league format, then re-age the stat line through a position-specific curve and re-score it in every future season. Dynasty value is the discounted sum.'),
('Every category has its own prior','Each projected category blends this season against the player\'s own age-adjusted six-season rate, weighted by games played over games-plus-K, with K taken from the stability table below. At 11 games that means 69 percent weight on this season for faceoffs and 19 percent for secondary assists. The same player can therefore be trusted on one line of his stat sheet and distrusted on another, which is the point.'),
('Where age still matters','The multi-season production prior scales each past season by the ratio of the fitted aging curve at the player\'s current age to the curve at the age he was then, so a 30-year-old gets credit for his age-25 season at what it implies about him now rather than at face value. That is the only place a curve is used.'),
('One ranking','Present value only: what the player is worth this season under the chosen format, measured as value over replacement at his own position. Nothing is projected forward and age does not move a player up or down the list. Age is shown because readers want it, not because it is scored.'),
('What present value is','The sum of weighted z-scores across the format\'s categories, each measured against the startable pool at that player\'s position, minus the value of the last startable player at that position. A value of zero is replacement level. Negative means he is below the last man a 12-team league would start.'),
('How stable is each category','Measured on 7,677 consecutive-season pairs, 2008-2026, 40 or more games in both seasons. r is the year-over-year correlation of the per-82 rate; K is the number of games at which the current season carries half the signal. Faceoff wins r = 0.943 (K = 5). Blocks 0.914 (8). Expected goals 0.909 (8). Shot quality 0.895 (10). Ice time 0.890 (10). Power play time 0.888 (10). Hits 0.884 (11). Shot attempts 0.884 (11). Shots on goal 0.877 (11). Points 0.839 (16). Penalty minutes 0.803 (20). Goals 0.796 (21). Power play points 0.788 (22). Assists 0.785 (22). Primary assists 0.736 (29). Takeaways 0.716 (33). Secondary assists 0.639 (46). Shorthanded points 0.322 (173).'),
('The finding in that table','The peripheral categories are the most predictable things in hockey and goals are among the least. Faceoffs, blocks and hits settle inside two weeks. Goals take a quarter of a season and secondary assists take most of one. A manager chasing a hot goal scorer in October is chasing the noisiest thing on the board.'),
('Goaltending','Measured on 583 pairs of 700-shot seasons. Goals saved above expected per shot repeats at r = 0.144, which is almost nothing: roughly 11,900 shots, about four full seasons, to reach half signal. Raw save percentage repeats better (0.313) only because it carries the stable shot-quality-faced component (0.641). Rebound control repeats best of all at 0.738, five times better than save work, and it is still not in the model: out of sample on 847 pairs it predicts next season\'s save work at r = -0.110, and in a joint fit its slope is -0.055. It is a repeatable style trait rather than a value skill. Repeatability is not value, and that distinction cost this model a term it had trusted.'),
('Goalie context','The two things a goalie does not control are estimated at the club level, because both of his team\'s goalies skate behind the same defence. Faced shot quality and shots faced per game are each regressed to the league mean on team games played, K = 22 and K = 24, fitted by predicting the rest of a club\'s season from its first N games. Unshrunk, the 17-game spread of both was WIDER than the spread of full seasons, which is proof it was mostly noise. Projected save percentage now spans 0.004 rather than 0.011, and given that save work repeats at 0.144 the genuinely predictable spread is about 0.005.'),
('Goalie starts','Every NHL game is started by somebody, so a club\'s shares must sum to one. Shrinking each goalie separately toward a league prior cannot know how many goalies share a team, so clubs summed to 0.909 and the model was discarding nine percent of all starts. Shares are now water-filled to each club\'s allocation under a ceiling of 0.78 of team games, which is the league-leading workload in each of 2022 through 2025 and the 95th percentile of every season since 2008. Start share itself blends this season against the goalie\'s career role: fitted on 1,064 season pairs, the best mix is 0.55 this season, 0.10 career, 0.35 league. Recent starts are weighted up on a three-game half-life, which is the only term that knows who holds the job now rather than who held it in October.'),
('Finishing','Separately, within-season variance decomposition on 2,079,360 shots says a skater needs about 550 shots for finishing to reach half signal, and finishing repeats year over year at r = 0.229. Finishing is shrunk toward each player\'s own recency-weighted career record, not toward league average.'),
('What that buys you','A player with 50 shots this season is 8 percent signal on finishing, so his hot or cold start is almost entirely noise. His shot quality, which is 90 percent repeatable, is the real information. Finishing is shrunk toward the player\'s own recency-weighted career record rather than toward league average.'),
('Assists','Primary and secondary assists are weighted separately, with secondary carrying half the signal. Assist share of on-ice goals is regressed toward the league rate of 0.427 per teammate goal.'),
('Replacement pool','Two different pools, and conflating them was a real bug. A z-score needs the spread of the players you choose among, which is everyone rostered; replacement level needs the value of the last man you would start. Sizing the z-score pool to the starting lineup made it too tight, and a tight pool inflates every score measured against it. Goalies took the worst of it: 10 teams times 2 starting slots is a 20-goalie baseline, but a 10-team keeper league rosters about 41, because managers stash goalies far more than skaters. A goalie just outside the tight pool scored -6.1 standard deviations when the honest figure was -3.9.'),
('Aging curves','Forwards peak 24-26, defensemen 25-28. There is no goalie curve, deliberately: on 838 consecutive-season pairs, goalie save work declines at every age from 21 onward, so there is no development effect to find and a curve showing one would be invented. Ages are exact to the day, measured to February 1 of the season\'s back half. The curves reach zero at 45.'),
('Round robin variance','A team power ranking that compares two projected means decides every category with certainty: a 0.1 percent edge wins it every week. Real weekly totals have spread, so the deterministic version manufactures separation. Corrected with coefficients of variation measured by a CLUSTER bootstrap of the 2026-27 game logs, resampling whole NHL games rather than individual player-games because two rostered players in the same game share a score, a power play and a goalie. Ignoring that correlation understated the variance of a team weekly total by 30 percent on goals, 60 on blocks, 65 on hits and 105 on shots. Measured CVs: wins 55 percent, saves 42, power-play points 34, goals 29, faceoffs 27, assists 26, blocks 25, hits 24, shots 21, ice time 19, save percentage 6. The correction cut the apparent talent spread across ten teams from 0.49 to 0.18, which means roster talent barely separates teams in this format once weekly noise is honest.'),
('What the validation is worth','The exposure adjustment is fitted, two free parameters per team, and it is fitted on the same totals it is then graded against. Three readings, and the honest one is the middle: no exposure gives a rank correlation of 0.39 with actual production; exposure predicted leave-one-team-out from transaction counts alone gives 0.58; exposure fitted in-sample gives 0.81. The 0.81 is partly the twenty parameters fitting the data and should not be quoted as validation. Dropping ice time and saves, the two categories exposure is fitted on and therefore matches exactly by construction, the in-sample figure only falls from 0.81 to 0.77, so the lift is real rather than pure circularity. Exposure has no independent measurement here at all: ESPN daily lineups are in no file, so it is only ever observed through the totals it explains.'),
('Statistical honesty','At ten teams every team-level reading is fragile. The pure-talent correlation with actual production is 0.35 with a 95 percent interval of minus 0.36 to plus 0.80 and p = 0.33: not distinguishable from zero. Of eleven per-category correlations, exactly one, faceoffs, survives a Holm correction for multiple comparisons. The blocks reading of minus 0.25 has an interval from minus 0.76 to plus 0.45, so describing blocks as having no predictive power was over-reading a single noisy number. Treat per-category gradings as directional at best until there are more matchups.'),
('Outside production data','A goals-above-replacement table is carried in the Regression watch sheet and is deliberately kept out of every value. Checked against its own inputs it is a restatement of what has already happened: its offensive component correlates 0.914 with current points per game and its goaltending component 0.926 with current save percentage, while carrying almost nothing from a goalie\'s career record (r = 0.133). Its defensive component tracks on-ice goals against (0.406) far better than on-ice expected goals against (0.157), meaning it credits skaters for their goalie\'s saves. Current per-game rates plus games played reconstruct 79 percent of it. Blending it in would undo the shrinkage this model exists to apply. The gap between it and the projection is the useful part, and that is what the sheet ranks.'),
('What it does not have','No zone entry or exit tracking, no RAPM, no quality-of-competition adjustment, no injury or contract modeling, no prospects without NHL games. Fourth-liners are flattered by soft minutes.'),
('Sample size','Teams have played 15 to 18 games. The career columns are the stable part; the current-season columns are not. Re-run weekly and the ranks will move most between 50 and 300.'),
('Within-season weights','The per-category weights above were fitted across seasons, which answers "predict next season." Present value asks "predict the rest of this one," and the 2026-27 game logs answer that directly by using each player\'s first N games to predict his remaining games. The two are not the same quantity. Role categories need almost no shrinkage, because a handful of games reveals current deployment while a six-season prior carries a stale one: ice time fits K = 1.5 against 12 across seasons, faceoffs 3 against 23. Scoring runs the other way, goals fitting K = 99 against 56, and blocks K = 148, meaning a career block rate beats anything 17 games have shown. Using the cross-season constants cost 14.6 percent of accuracy on ice time and 13.3 percent on faceoffs, and under 1 percent everywhere else.'),
('Columns','p_G through p_FOW are projected per-82 totals. finish is career-informed finishing talent in goals above expected per shot. relxG is 5v5 expected-goals share minus the player\'s own team. cSH and cFOE are recency-weighted career shots and goals above expected. value is present value under the chosen format.'),
('Ages','Exact to the day, measured to February 1 of the season\'s back half. The Age src column says where each one came from: lookup is MoneyPuck\'s player file; manual is a date verified against Wikipedia or Hockey-Reference and kept in data/manual_ages.csv; external-age is an integer age from an outside table, used only where no birth date exists anywhere, and checked against 734 players who have both, an integer age differs from the exact one by Uniform[0,1) with mean 0.530 and sd 0.301, so adding half a year lands inside four months; debut-estimate is inferred from first NHL season plus the measured median debut age of 23.05 and is the last resort. Nothing is imputed from a pool median. As of this build, zero players inside the top 400 carry an estimated age.'),
('Data','All free: moneypuck.com/data.htm for skaters, goalies, teams, lines and shot-level files, and the player lookup for birth dates.')]
r=4
for a,b in rows:
    ws.cell(r,1,a).font=B; ws.cell(r,1).alignment=Alignment(vertical='top')
    c=ws.cell(r,2,b); c.font=N; c.alignment=Alignment(wrap_text=True,vertical='top')
    ws.row_dimensions[r].height=max(15,13.5*(len(b)//100+1)); r+=1
ws.column_dimensions['A'].width=24; ws.column_dimensions['B'].width=118

SK=['rank','name','team','pos','age','age_source','hand','GP','p_TOI','p_G','p_A','p_P','p_PPP','p_SOG','p_HIT',
    'p_BLK','p_FOW','value','tier','finish','relxG','cSH','cFOE','prior_cats']
NICE={'rank':'Rank','name':'Player','team':'NHL','pos':'Pos','age':'Age','age_source':'Age src','hand':'Hand','GP':'GP',
 'p_TOI':'TOI/gm','p_G':'G/82','p_A':'A/82','p_P':'P/82','p_PPP':'PPP/82','p_SOG':'SOG/82',
 'p_HIT':'HIT/82','p_BLK':'BLK/82','p_FOW':'FOW/82','finish':'Finish talent','relxG':'Rel xG%',
 'cSH':'Career shots','cFOE':'Career FOE','value':'Present value','tier':'Tier',
 'prior_cats':'Prior cats'}
W={'Rank':6,'Player':23,'NHL':6,'Pos':5,'Age':6,'Age src':11,'Hand':6,'GP':5,'TOI/gm':8,'Finish talent':11,
   'Rel xG%':8,'Career shots':11,'Career FOE':10,'Present value':12,'Tier':8,'Prior cats':9}
for fmt in ['points','points_peripherals','categories_standard','categories_deep']:
    d=pd.read_csv(PATHS.OUT_D+f'dynasty_{fmt}.csv')
    d['finish']=(d.finish*100).round(2)
    d=d[SK].head(400)
    ws=wb.create_sheet(LABEL[fmt][:31])
    ws['A1']=LABEL[fmt]; ws['A1'].font=T1; ws['A2']=DESC[fmt]+'  Ranked by present value: what the player is worth this season under this format.'
    ws['A2'].font=SUB; ws.sheet_view.showGridLines=False
    ws.merge_cells(start_row=1,start_column=1,end_row=1,end_column=len(SK))
    ws.merge_cells(start_row=2,start_column=1,end_row=2,end_column=len(SK))
    hr=4
    for j,c in enumerate(SK,1):
        cell=ws.cell(hr,j,NICE[c]); cell.fill=HDR; cell.font=HF
        cell.alignment=Alignment(horizontal='center',wrap_text=True,vertical='center')
    ws.row_dimensions[hr].height=30
    for i,(_,row) in enumerate(d.iterrows(),hr+1):
        for j,c in enumerate(SK,1):
            v=row[c]; v=None if (isinstance(v,float) and np.isnan(v)) else v
            if isinstance(v,float): v=round(v,3)
            cell=ws.cell(i,j,v); cell.font=N; cell.border=THIN
            cell.alignment=Alignment(horizontal='left' if c=='name' else 'center')
        if row['pos'] in POS: ws.cell(i,4).fill=PatternFill('solid',fgColor=POS[row['pos']])
        t=row['tier']
        if t in TIER: ws.cell(i,len(SK)).fill=PatternFill('solid',fgColor=TIER[t])
    last=hr+len(d)
    ws.auto_filter.ref=f'A{hr}:{get_column_letter(len(SK))}{last}'
    ws.freeze_panes=f'C{hr+1}'
    for nm in ['Present value','Finish talent','Rel xG%']:
        L=get_column_letter([NICE[c] for c in SK].index(nm)+1)
        ws.conditional_formatting.add(f'{L}{hr+1}:{L}{last}',
          ColorScaleRule(start_type='min',start_color='FFC7CE',mid_type='percentile',mid_value=50,
                         mid_color='FFEB9C',end_type='max',end_color='C6EFCE'))
    for j,c in enumerate(SK,1): ws.column_dimensions[get_column_letter(j)].width=W.get(NICE[c],9)
# ---- Regression watch: produced-versus-projected, from outside GAR data ----
d=pd.read_csv(PATHS.OUT_D+'dynasty_points.csv')
m=d[d.gar.notna()&(d.GP>=6)].copy()
m['gap']=m.gar_regress
RC=['rank','name','team','group','age','GP','gar','gar_off','gar_def','value','gap']
RN={'rank':'Rank','name':'Player','team':'NHL','group':'Grp','age':'Age','GP':'GP','gar':'GAR total',
    'gar_off':'GAR off','gar_def':'GAR def','value':'Model value','gap':'Produced - projected'}
ws=wb.create_sheet('Regression watch')
ws['A1']='Regression watch'; ws['A1'].font=T1
ws['A2']=('Goals above replacement is a record of what has happened; the model projects what happens next. '
          'The gap between them is the regression signal. Produced minus projected is the difference of two '
          'percentile ranks inside the player\'s own position group, so +0.60 means he sits 60 percentile points '
          'higher on results than on projection. Positive is a sell candidate, negative is a buy. GAR is never in '
          'any value column: it correlates 0.914 with current points per game and 0.926 with current save '
          'percentage, so it is a restatement of the sample, not a forecast. Minimum 6 games played.')
ws['A2'].font=SUB; ws.sheet_view.showGridLines=False
ws.merge_cells(start_row=1,start_column=1,end_row=1,end_column=len(RC))
ws.merge_cells(start_row=2,start_column=1,end_row=2,end_column=len(RC))
ws.row_dimensions[2].height=62
ws['A2'].alignment=Alignment(wrap_text=True,vertical='top')
r=4
for lab,sub in [('Producing above what the model will sustain  (sell high)',m.nlargest(40,'gap')),
                ('Model likes them more than results do  (buy low)',m.nsmallest(40,'gap'))]:
    ws.cell(r,1,lab).font=Font(name=F,bold=True,size=11,color='1F3864'); r+=1
    for j,c in enumerate(RC,1):
        cell=ws.cell(r,j,RN[c]); cell.fill=HDR; cell.font=HF
        cell.alignment=Alignment(horizontal='center',wrap_text=True,vertical='center')
    ws.row_dimensions[r].height=28; hr=r; r+=1
    for _,row in sub.iterrows():
        for j,c in enumerate(RC,1):
            v=row[c]; v=None if (isinstance(v,float) and np.isnan(v)) else v
            if isinstance(v,float): v=round(v,3)
            cell=ws.cell(r,j,v); cell.font=N; cell.border=THIN
            cell.alignment=Alignment(horizontal='left' if c=='name' else 'center')
        r+=1
    L=get_column_letter(len(RC))
    ws.conditional_formatting.add(f'{L}{hr+1}:{L}{r-1}',
      ColorScaleRule(start_type='min',start_color='C6EFCE',mid_type='percentile',mid_value=50,
                     mid_color='FFEB9C',end_type='max',end_color='FFC7CE'))
    r+=2
for j,c in enumerate(RC,1):
    ws.column_dimensions[get_column_letter(j)].width={'Player':23,'Produced - projected':20,
        'Model value':12,'GAR total':10,'GAR off':9,'GAR def':9}.get(RN[c],7)

# ---- Goalies: skill, club and job kept apart --------------------------------
gq=pd.read_csv(PATHS.OUT_D+'dynasty_points.csv'); gq=gq[gq.pos=='G'].copy()
gq['grk']=gq.value.rank(ascending=False,method='min').astype(int)
gq=gq.sort_values('grk')
GC=['grk','name','team','age','GP','g_skill','g_skill_rk','g_defence','g_cat_rate',
    'g_starts','g_opp','g_opp_rk','g_split','p_W','p_SV','p_SVP','value','g_note']
GN={'grk':'Rk','name':'Goalie','team':'NHL','age':'Age','GP':'GP','g_skill':'Skill /1000',
    'g_skill_rk':'Skill rk','g_defence':'Club /1000','g_cat_rate':'SV% credit',
    'g_starts':'Starts','g_opp':'Opp','g_opp_rk':'Opp rk','g_split':'Skill - job',
    'p_W':'W','p_SV':'SV','p_SVP':'SV%','value':'Value','g_note':'Read this before quoting the rank'}
ws=wb.create_sheet('Goalies')
ws['A1']='Goalies: skill, club and job'; ws['A1'].font=T1
ws['A2']=('A projected save percentage is three things added together and only one belongs to the goalie: '
          'the league average, how hard the shots his club lets through are (Club), and how well he stops '
          'what he faces (Skill). Skill is team-free, in goals saved above expected per 1000 shots, already '
          'shrunk for sample. Club is his blue line, not him. SV% credit is what the category will actually '
          'read, which is Skill plus Club, and it is the right number for your lineup and the wrong number '
          'for judging a goalie. Value is two thirds counting categories here, so a Rk is a claim about '
          'workload and club as much as ability: when Skill and Opp disagree by 25 percentile points the '
          'last column says so. Sorted by value.')
ws['A2'].font=SUB; ws.sheet_view.showGridLines=False
ws.merge_cells(start_row=1,start_column=1,end_row=1,end_column=len(GC))
ws.merge_cells(start_row=2,start_column=1,end_row=2,end_column=len(GC))
ws.row_dimensions[2].height=76
ws['A2'].alignment=Alignment(wrap_text=True,vertical='top')
for j,c in enumerate(GC,1):
    cell=ws.cell(4,j,GN[c]); cell.fill=HDR; cell.font=HF
    cell.alignment=Alignment(horizontal='center',wrap_text=True,vertical='center')
ws.row_dimensions[4].height=30
r=5
for _,row in gq.iterrows():
    for j,c in enumerate(GC,1):
        v=row[c]; v=None if (isinstance(v,float) and np.isnan(v)) else v
        if isinstance(v,float): v=round(v,3)
        cell=ws.cell(r,j,v); cell.font=N; cell.border=THIN
        cell.alignment=Alignment(horizontal='left' if c in('name','g_note') else 'center')
    r+=1
for col,L in [('g_skill','F'),('g_split','M')]:
    ws.conditional_formatting.add(f'{L}5:{L}{r-1}',
      ColorScaleRule(start_type='min',start_color='FFC7CE',mid_type='percentile',mid_value=50,
                     mid_color='FFEB9C',end_type='max',end_color='C6EFCE'))
for j,c in enumerate(GC,1):
    ws.column_dimensions[get_column_letter(j)].width={'Goalie':20,
      'Read this before quoting the rank':52,'Skill /1000':10,'Club /1000':10,
      'SV% credit':10,'Skill - job':10,'Skill rk':8,'Opp rk':7}.get(GN[c],7)

PATHS.ensure_dirs()
p=PATHS.OUT_D+'NHL-Dynasty-Model-Rankings.xlsx'
wb.save(p); print('saved',p)
