import sys, json
sys.path.insert(0,"/home/user/Range-Predictor")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pipeline.features import build_features, load_frames, FEATURE_SETS
R="/home/user/Range-Predictor"; F=R+"/report/figures/"
pal=["#0173b2","#de8f05","#029e73","#d55e00","#cc78bc","#ca9161","#fbafe4","#949494","#ece133","#56b4e9","#594632"]
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.25,"axes.axisbelow":True,"font.size":11})
up,down,neu=pal[2],pal[3],pal[7]
out={}
fr=load_frames()
uni=pd.DataFrame(json.load(open(R+"/data/universe.json"))); sec=uni.set_index("ticker").sector
px=fr["prices"]; out["prices_universe_rows"]=len(px)
# features before/after warm-up drop
feat=build_features(fr["prices"],fr["macro"],fr["news"])
out["features_shape"]=feat.shape
out["feat_nulls"]=int(feat[FEATURE_SETS["price_news"]].isna().sum().sum())
out["feat_target_known"]=int(feat.target_up.notna().sum())
out["feat_range"]=(str(feat.date.min().date()),str(feat.date.max().date()))
# returns
close=px.pivot(index="date",columns="ticker",values="close"); stock=close.drop(columns="SPY")
ret=stock.pct_change(fill_method=None)*100
d=ret.stack().dropna()
out["ret_stats"]=dict(n=len(d),mean=d.mean(),median=d.median(),mode=float(d.round(1).mode()[0]),std=d.std(),min=d.min(),max=d.max(),skew=d.skew(),kurt=d.kurt(),q1=d.quantile(.25),q3=d.quantile(.75))
lo,hi=d.quantile(.25)-1.5*(d.quantile(.75)-d.quantile(.25)),d.quantile(.75)+1.5*(d.quantile(.75)-d.quantile(.25))
out["iqr_outliers"]=float(((d<lo)|(d>hi)).mean()); out["iqr_bounds"]=(lo,hi)
s=d.stack() if False else d
out["min_ret_at"]=str(d.idxmin()); out["max_ret_at"]=str(d.idxmax())
# summary table for numeric vars
vol=px[px.ticker!="SPY"].volume/1e6
m=fr["macro"]
tab=pd.DataFrame({"Daily return (%)":d.describe(),"Volume (millions)":vol.describe(),"VIX":m.vix.describe(),"10y yield TNX (%)":m.tnx.describe(),"WTI oil (USD)":m.oil.describe(),"Gold (USD)":m.gold.describe()}).T
tab.to_csv(F+"summary_stats.csv"); out["summary"]=tab.round(3).to_dict("index")
# 14 boxplot returns by sector
long=ret.stack().rename("r").reset_index(); long["sector"]=long.ticker.map(sec)
order=long.groupby("sector").r.std().sort_values().index
fig,ax=plt.subplots(figsize=(11,5.5),layout="constrained")
ax.boxplot([long.loc[long.sector==s,"r"].dropna() for s in order],tick_labels=order,vert=False,showfliers=True,flierprops=dict(marker=".",ms=2,alpha=.3,color=neu),medianprops=dict(color=pal[3]))
ax.set(xlim=(-15,15),title="Utilities and Consumer Staples have the narrowest daily return spread",xlabel="Daily return (%), clipped to ±15% for display",ylabel="")
fig.savefig(F+"14_sector_boxplot.png",dpi=150,facecolor="white"); plt.close(fig)
out["sector_std"]=long.groupby("sector").r.std().round(2).sort_values().to_dict()
# 15 sentiment pie
lab=fr["news"]; sc=lab.sentiment.value_counts().reindex([1,0,-1])
fig,ax=plt.subplots(figsize=(6,6),layout="constrained")
ax.pie(sc,labels=["Positive","Neutral","Negative"],colors=[up,neu,down],autopct="%1.1f%%",startangle=90,wedgeprops=dict(edgecolor="white"),textprops=dict(fontsize=12))
ax.set_title("Neutral and positive headlines outnumber negative ones ~14 to 1")
fig.savefig(F+"15_sentiment_pie.png",dpi=150,facecolor="white"); plt.close(fig)
out["sent_counts"]=sc.to_dict()
# 16 day of week up-rate
dd=feat.dropna(subset=["target_up"]).copy(); dd["wd"]=pd.to_datetime(dd.target_date).dt.day_name()
days=["Monday","Tuesday","Wednesday","Thursday","Friday"]
wr=dd.groupby("wd").target_up.mean().reindex(days)*100; wm=dd.groupby("wd").ret_next.mean().reindex(days)*100
fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
axs[0].bar(days,wr,color=[up if v>=50 else down for v in wr]); axs[0].axhline(50,color=".4",ls="--",lw=1); axs[0].set(ylim=(45,56),title="Share of up sessions by weekday",ylabel="Up sessions (%)")
axs[1].bar(days,wm,color=[up if v>=0 else down for v in wm]); axs[1].axhline(0,color=".4",lw=1); axs[1].set(title="Mean return by weekday",ylabel="Mean daily return (%)")
for a in axs: a.tick_params(axis="x",rotation=20)
fig.savefig(F+"16_weekday.png",dpi=150,facecolor="white"); plt.close(fig)
out["weekday_up"]=wr.round(2).to_dict(); out["weekday_mean"]=wm.round(3).to_dict()
# 17 feature correlation heatmap (multivariate)
cols=["ret_1","ret_5","ret_20","vol_20","rsi_14","macd","dist_sma20","volume_z20","hl_range","vix","spy_ret_1","n_news","sent_mean","ret_next"]
c=feat[cols].corr()
fig,ax=plt.subplots(figsize=(10,8.5),layout="constrained")
im=ax.imshow(c,vmin=-1,vmax=1,cmap="RdBu_r"); ax.grid(False)
ax.set_xticks(range(len(cols)),cols,rotation=45,ha="right"); ax.set_yticks(range(len(cols)),cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j,i,f"{c.iloc[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if abs(c.iloc[i,j])>.6 else "#222")
fig.colorbar(im,ax=ax,label="Pearson r"); ax.set_title("Features correlate with each other, but not with next-day return (ret_next)")
fig.savefig(F+"17_feature_heatmap.png",dpi=150,facecolor="white"); plt.close(fig)
cc=c.where(np.triu(np.ones(c.shape,bool),1)).stack(); out["top_feat_pairs"]=cc.abs().sort_values(ascending=False).head(6).index.tolist(); out["top_feat_vals"]=[round(cc[p],3) for p in out["top_feat_pairs"]]
out["ret_next_corr"]=c.ret_next.drop("ret_next").round(3).to_dict()
# 18 VIX regime vs abs return (bivariate)
dd["vixb"]=pd.cut(dd.vix,[0,15,20,25,30,100],labels=["<15","15–20","20–25","25–30","30+"])
vb=dd.groupby("vixb",observed=True).agg(absr=("ret_next",lambda x:(x.abs()*100).mean()),upr=("target_up","mean"),n=("ret_next","size"))
fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
ax.bar(vb.index.astype(str),vb.absr,color=pal[0]); ax.set(title="Next-day moves are about 2.6× larger when VIX is above 30 than below 15",xlabel="VIX level on day t",ylabel="Mean |next-day return| (%)")
fig.savefig(F+"18_vix_regime.png",dpi=150,facecolor="white"); plt.close(fig)
out["vix_regime"]=vb.round(4).to_dict("index")
# 19 model vs baselines
met=json.load(open(R+"/models/metrics.json"))
names=["Random","Momentum (yesterday repeats)","Price-only XGBoost","Always up","Price + news XGBoost"]
vals=[50,met["baselines"]["momentum_1d"]*100,met["models"]["price"]["accuracy"]*100,met["baselines"]["always_up"]*100,met["models"]["price_news"]["accuracy"]*100]
fig,ax=plt.subplots(figsize=(9,4.2),layout="constrained")
ax.barh(names,vals,color=[neu,neu,pal[0],neu,pal[2]]); ax.set(xlim=(48,53),xlabel="Directional accuracy, 2021–2023 walk-forward (%)",title="All models sit within ±0.4 pts of the always-up baseline")
for i,v in enumerate(vals): ax.text(v+.05,i,f"{v:.2f}%",va="center")
fig.savefig(F+"19_model_vs_baseline.png",dpi=150,facecolor="white"); plt.close(fig)
# 20 confident calls
cc2=pd.read_csv(R+"/data/csv/research_news_confident_calls_30_stocks.csv"); out["conf"]=cc2.to_dict("records")
fig,ax=plt.subplots(figsize=(9,4.2),layout="constrained")
lbl=["Price, 2023","Price, 2026 holdout","Price+news, 2023","Price+news, 2026 holdout"]
ax.bar(lbl,cc2.hit*100,color=[pal[0],pal[0],pal[2],pal[2]]); ax.axhline(cc2.always_up.iloc[0]*100,color=".4",ls="--",lw=1,label="Always-up base rate (2023)")
for i,(h,t) in enumerate(zip(cc2.hit,cc2.trades)): ax.text(i,h*100+.6,f"{h*100:.1f}%\n({t} trades)",ha="center",fontsize=9)
ax.set(ylim=(40,75),ylabel="Hit rate of high-confidence calls (%)",title="High-confidence calls beat the base rate in 2023, but few trades"); ax.legend(frameon=False,loc="upper right")
fig.savefig(F+"20_confident_calls.png",dpi=150,facecolor="white"); plt.close(fig)
# preprocessing before/after
raw=pd.read_parquet(R+"/data/news_raw.parquet"); out["unique_titles"]=raw.title.nunique()
ar=pd.read_parquet(R+"/data/news_raw_alpaca.parquet"); out["alpaca_ts_dtype"]=str(ar.ts.dtype)
print(json.dumps(out,indent=1,default=str))
