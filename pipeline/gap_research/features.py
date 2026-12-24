"""107-stock research table: features known at the close, next-open gap features (N_*), targets (T_*).

Run: python -m pipeline.gap_research.features OUT_DIR/d.pq
"""
import sys
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from pipeline.research import _one
from pipeline.config import DATA
from pipeline.features import _macro_feats
def f(g):
    g=g.sort_values('date').reset_index(drop=True); x=_one(g).reset_index(drop=True)
    x=x.drop(columns=[c for c in x if c.startswith(('ret_next','ret_fwd','tb'))],errors='ignore')
    o,h,l,c=g.open,g.high,g.low,g.close
    lr=np.log(h/l); 
    for n in (1,5,20,60): x[f'lr_{n}']=np.log(lr.rolling(n).mean().replace(0,np.nan))
    med=lr.rolling(20).median(); x['lr_rel']=np.log((lr/med).replace(0,np.nan))
    x['T_date']=g.date.shift(-1); x['N_gap']=o.shift(-1)/c-1
    x['T_cc']=c.shift(-1)/c-1; x['T_oc']=c.shift(-1)/o.shift(-1)-1; x['T_range']=lr.shift(-1); x['T_med']=med
    return x
if __name__=='__main__':
    p=pd.read_parquet(DATA/'prices_research.parquet'); p['date']=pd.to_datetime(p.date)
    with ProcessPoolExecutor(4) as e: d=pd.concat(list(e.map(f,[g for _,g in p.groupby('ticker')])),ignore_index=True)
    s=d[d.ticker=='SPY'].set_index('date'); d=d[d.ticker!='SPY']
    for k in ('ret_1','ret_5','ret_21','vol_20','lr_1','lr_5','lr_20','N_gap','intraday','overnight'): d[('N_spy_gap' if k=='N_gap' else 'spy_'+k)]=d.date.map(s[k])
    d['N_mean_gap']=d.groupby('date').N_gap.transform('mean'); d['N_rel_gap']=d.N_gap-d.N_mean_gap; d['N_gap_vol']=d.N_gap/d.vol_20
    d['breadth']=d.groupby('date').ret_1.transform(lambda r:(r>0).mean()); d['rel_1']=d.ret_1-d.groupby('date').ret_1.transform('mean'); d['rel_5']=d.ret_5-d.groupby('date').ret_5.transform('mean')
    m=_macro_feats(pd.read_parquet(DATA/'macro.parquet').assign(date=lambda x:pd.to_datetime(x.date)))[['date','vix','vix_chg_5','tnx_chg_5']]
    d=d.merge(m,on='date',how='left')
    e=pd.read_parquet(DATA/'earnings_dates.parquet'); e['ts']=pd.to_datetime(e.ts,utc=True).dt.tz_convert('America/New_York')
    # session that carries the reaction: before 16:00 -> that day, else next day
    day=(e.ts+pd.to_timedelta((e.ts.dt.hour>=16).astype(int),unit='D')).dt.tz_localize(None).dt.normalize()
    E=set(zip(e.ticker,day)); d['N_earn']=[float((t,x) in E) for t,x in zip(d.ticker,d.T_date)]
    d=d[d.T_cc.notna()&d.vol_20.notna()].replace([np.inf,-np.inf],np.nan); d.to_parquet(sys.argv[1]); print(d.shape, list(d))
