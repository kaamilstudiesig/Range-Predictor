"""Long/short profit of the open-to-close peer ranking, by trading cost. It fails on 2024+.

Run: GAP_DIR=OUT_DIR python -m pipeline.gap_research.pnl hold.pq
"""
import os
import sys
import pandas as pd,numpy as np
q=pd.read_parquet(os.environ.get('GAP_DIR','.')+'/'+sys.argv[1]); E=q[q.k.str[0]=='E'].copy()
E['rk']=E.groupby('date').p.rank(pct=True); E['rg']=-(E.N_gap-E.groupby('date').N_gap.transform('mean')); E['rgk']=E.groupby('date').rg.rank(pct=True)
def book(r,c,lab):
    l=E[E[r]>1-c].groupby('date').T_oc.mean(); s=E[E[r]<=c].groupby('date').T_oc.mean(); g=(l-s)/2; g=g.dropna()
    for bp in (0,2,5):
        n=g-2*bp/1e4; print(f'{lab:26s} cost {bp}bp/side: mean/day {n.mean()*1e4:6.2f}bp sharpe {n.mean()/n.std()*252**.5:5.2f} t {n.mean()/n.std()*len(n)**.5:5.2f}', end=' | ' if bp<5 else '\n')
    return g
g=book('rk',.1,'model decile L/S'); book('rk',.2,'model quintile L/S'); book('rgk',.1,'fade relative gap decile')
print('by year gross bp',(g.groupby(g.index.year).mean()*1e4).round(1).to_dict())
top=E[E.rk>.9]; print('long-only top decile open->close bp',top.groupby('date').T_oc.mean().mean()*1e4,' all',E.groupby('date').T_oc.mean().mean()*1e4)
