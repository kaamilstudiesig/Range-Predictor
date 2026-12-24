"""Walk-forward of seven targets. Setup was chosen on 2019-2023; 2024+ was run once.

Run: GAP_DIR=OUT_DIR python -m pipeline.gap_research.walk 2019-01-01 2024-01-01 6MS dev.pq [ABEF]
     GAP_DIR=OUT_DIR python -m pipeline.gap_research.walk 2024-01-01 2026-12-01 6MS hold.pq ABEF
"""
import os
import sys,numpy as np,pandas as pd,xgboost as xgb
from concurrent.futures import ProcessPoolExecutor
S=os.environ.get('GAP_DIR','.')+'/'
D=pd.read_parquet(S+'d.pq')
ALL=[c for c in D if c not in('date','ticker','T_date') and not c.startswith('T_') and D[c].dtype.kind in 'fi']
CL=[c for c in ALL if not c.startswith('N_')]; OP=ALL
D['y_cc']=D.T_cc>0; D['y_oc']=D.T_oc>0
D['y_oc_rel']=D.T_oc>D.groupby('date').T_oc.transform('median'); D['y_cc_rel']=D.T_cc>D.groupby('date').T_cc.transform('median')
D['y_range']=D.T_range>D.T_med
D['y_bigmove']=D.T_cc.abs()>0.6745*D.vol_20
X={'A direction, known at close':('y_cc',CL),'B direction, with opening gap':('y_cc',OP),'C open-to-close, with gap (tradable)':('y_oc',OP),
'D beats peers, close-to-close':('y_cc_rel',CL),'E beats peers, open-to-close w/ gap':('y_oc_rel',OP),'F range > usual, known at close':('y_range',CL+['N_earn']),'G big move, known at close':('y_bigmove',CL+['N_earn'])}
P=dict(n_estimators=150,max_depth=4,learning_rate=.05,subsample=.7,colsample_bytree=.6,min_child_weight=300,reg_lambda=20,tree_method='hist',n_jobs=1,random_state=1)
def job(a):
    k,s,e=a; y,f=X[k]; w=D[(D.date>=s)&(D.date<e)]; tr=D[D.T_date<w.date.min()+pd.Timedelta(days=1)]
    m=xgb.XGBClassifier(**P).fit(tr[f].astype('float32'),tr[y]); q=w[['date','ticker','N_gap','N_spy_gap','T_cc','T_oc','T_range','T_med','lr_rel']].copy(); q['y']=w[y]; q['p']=m.predict_proba(w[f].astype('float32'))[:,1]; q['k']=k; return q
def tday(a,b,date): 
    d=(a.astype(float)-b.astype(float)).groupby(date).mean(); return d.mean()/(d.std()/len(d)**.5) if d.std()>0 else 0
def rep(r):
    from sklearn.metrics import roc_auc_score
    o=[]
    for k,q in r.groupby('k'):
        c=(q.p>=.5)==q.y; maj=q.y.mean()>=.5; b=(q.y==maj); hi=(q.p-.5).abs(); z=hi>=hi.quantile(.9)
        o.append(dict(k=k,n=len(q),acc=c.mean(),always=b.mean(),t=tday(c,b,q.date),auc=roc_auc_score(q.y,q.p),conf10=c[z].mean(),conf10_base=b[z].mean(),confdays=q.date[z].nunique()))
    print(pd.DataFrame(o).round(4).to_string(index=False))
if __name__=='__main__':
    a,b,freq,out=sys.argv[1:5]; ks=list(X) if len(sys.argv)<6 else [k for k in X if k[0] in sys.argv[5]]
    e=pd.date_range(a,b,freq=freq).tolist(); e.append(pd.Timestamp(b)) if e[-1]<pd.Timestamp(b) else 0
    with ProcessPoolExecutor(4) as ex: r=pd.concat(list(ex.map(job,[(k,s,t) for k in ks for s,t in zip(e,e[1:])])))
    r.to_parquet(S+out); rep(r)
    q=r[r.k.str[0]=='B']
    if len(q): print('naive gap sign:',((q.N_gap>0)==q.y).mean(),' SPY gap sign:',((q.N_spy_gap>0)==q.y).mean())
    q=r[r.k.str[0]=='F']
    if len(q): print('range persistence baseline:',((q.lr_rel>0)==q.y).mean())
