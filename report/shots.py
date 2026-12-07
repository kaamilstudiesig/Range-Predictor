# Render code + output as notebook-style "screenshots"
import textwrap, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.styles import get_style_by_name
sys.path.insert(0,"/home/user/Range-Predictor")
F="/home/user/Range-Predictor/report/figures/"
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",26)
bold=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",26)
style=get_style_by_name("default")
LH=36; PAD=30; GUT=150
def color(tok):
    while tok not in style.styles or not style.style_for_token(tok)["color"]:
        if tok.parent is None: return "#000000"
        tok=tok.parent
    c=style.style_for_token(tok)["color"]; return "#"+c if c else "#000"
def render(name, n, code, output):
    code=textwrap.dedent(code).strip("\n"); output=textwrap.dedent(output).strip("\n")
    cl=code.split("\n"); ol=output.split("\n") if output else []
    W=max([len(l) for l in cl+ol]+[60])*16+GUT+PAD*3
    H=PAD*2+LH*len(cl)+20+(PAD+LH*len(ol)+20 if ol else 0)
    img=Image.new("RGB",(W,H),"white"); d=ImageDraw.Draw(img)
    d.rectangle([GUT,PAD-10,W-PAD,PAD+LH*len(cl)+10],fill="#f5f5f5",outline="#cfcfcf")
    d.text((20,PAD),f"In [{n}]:",font=font,fill="#303f9f")
    x,y=GUT+15,PAD
    for tok,val in lex(code,PythonLexer()):
        for i,part in enumerate(val.split("\n")):
            if i: x,y=GUT+15,y+LH
            if part: d.text((x,y),part,font=font,fill=color(tok)); x+=d.textlength(part,font=font)
    if ol:
        y0=PAD+LH*len(cl)+20+PAD//2
        d.text((20,y0),f"Out[{n}]:",font=font,fill="#d84315")
        for i,l in enumerate(ol): d.text((GUT+15,y0+i*LH),l,font=font,fill="#222")
    img.save(F+name)
import io,contextlib,pandas as pd,numpy as np
def run(snip):
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): exec(textwrap.dedent(snip),G)
    return buf.getvalue()
G={}
pd.set_option("display.width",140)
s1='''
import pandas as pd
news = pd.read_parquet("data/news_raw.parquet")
prices = pd.read_parquet("data/prices.parquet")
macro = pd.read_parquet("data/macro.parquet")
for name, df in {"news": news, "prices": prices, "macro": macro}.items():
    print(f"{name:7s} shape={df.shape}  missing={int(df.isna().sum().sum())}")
news["date"] = news["ts"].dt.normalize()
print("duplicate (ticker,date,title):", news.duplicated(["ticker","date","title"]).sum())
print("duplicate (date,ticker) price rows:", prices.duplicated(["date","ticker"]).sum())
print("close <= 0:", (prices.close <= 0).sum(), "| high < low:", (prices.high < prices.low).sum())
print("negative oil prints:", (macro.oil < 0).sum(), macro.loc[macro.oil.idxmin(), ["date","oil"]].tolist())
'''
import os; os.chdir("/home/user/Range-Predictor")
render("code_01_quality_checks.png",1,s1,run(s1))
s2='''
alp = pd.read_parquet("data/news_raw_alpaca.parquet")
print("before:", alp["ts"].dtype, "| example:", alp["ts"].iloc[0])
alp["ts"] = pd.to_datetime(alp["ts"], utc=True)        # text -> UTC datetime
print("after: ", alp["ts"].dtype, "| example:", alp["ts"].iloc[0])
print("unique headline texts to label:", news["title"].str.strip().nunique(), "of", len(news))
'''
render("code_02_dtypes.png",2,s2,run(s2))
s3='''
def assign_trading_day(ts, trading_days):
    """UTC timestamp -> trading day it belongs to (weekend/holiday rolled forward)."""
    d = pd.to_datetime(ts, utc=True).dt.tz_convert(None).dt.normalize()
    idx = trading_days.searchsorted(d.values, side="left")
    ok = idx < len(trading_days)
    out = pd.Series(pd.NaT, index=ts.index, dtype="datetime64[ns]")
    out[ok] = trading_days[idx[ok]]
    return out

# macro series trade on different calendars -> align to NYSE days, forward-fill gaps
wide = wide.reindex(wide.index.union(trading_days)).sort_index().ffill().reindex(trading_days)
'''
render("code_03_alignment.png",3,s3,"")
s4='''
from pipeline.features import load_frames, build_features
fr = load_frames()
print("price rows (30 tickers + SPY):", len(fr["prices"]))
feat = build_features(fr["prices"], fr["macro"], fr["news"])
#   inside build_features:  news counts NaN -> 0,  inf -> NaN,
#   drop first 50 sessions per ticker (SMA-50 warm-up),  assert target_date > date
print("feature table:", feat.shape, "| missing values:", int(feat.isna().sum().sum()) )
print("rows with known target:", feat.target_up.notna().sum())
'''
render("code_04_features.png",4,s4,run(s4))
s5='''
ret = prices.pivot(index="date", columns="ticker", values="close").drop(columns="SPY")
r = (ret.pct_change(fill_method=None) * 100).stack().dropna()
print(r.describe().round(3).to_string())
print("mode (0.1% bins):", r.round(1).mode()[0], "| skew:", round(r.skew(),3), "| excess kurtosis:", round(r.kurt(),2))
q1, q3 = r.quantile([.25, .75]); iqr = q3 - q1
print(f"IQR outliers (outside {q1-1.5*iqr:.2f}% .. {q3+1.5*iqr:.2f}%): {((r<q1-1.5*iqr)|(r>q3+1.5*iqr)).mean():.2%}")
'''
prices=pd.read_parquet("data/prices.parquet"); prices=prices[prices.ticker.isin(set(pd.read_json("data/universe.json").ticker)|{"SPY"})]; G["prices"]=prices
render("code_05_univariate.png",5,s5,run(s5))
s6='''
labels = fr["news"]
print(labels["category"].value_counts().to_string())
print(labels["sentiment"].map({1:"positive",0:"neutral",-1:"negative"}).value_counts().to_string())
'''
render("code_06_categorical.png",6,s6,run(s6))
s7='''
cols = ["ret_1","ret_5","ret_20","vol_20","rsi_14","macd","dist_sma20","volume_z20",
        "hl_range","vix","spy_ret_1","n_news","sent_mean","ret_next"]
corr = feat[cols].corr()
print(corr["ret_next"].drop("ret_next").sort_values().round(3).to_string())
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
'''
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; G["plt"]=plt
render("code_07_heatmap.png",7,s7,run(s7)); plt.close("all")
s8='''
feat["vix_band"] = pd.cut(feat.vix, [0,15,20,25,30,100], labels=["<15","15-20","20-25","25-30","30+"])
print(feat.groupby("vix_band", observed=True)
          .agg(mean_abs_next=("ret_next", lambda x: (x.abs()*100).mean()),
               up_rate=("target_up", "mean"), n=("ret_next", "size")).round(3).to_string())
'''
render("code_08_bivariate.png",8,s8,run(s8))
