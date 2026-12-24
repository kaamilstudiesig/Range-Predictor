"""Compile the active Python XGBoost model into a TradingView Pine v6 indicator."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.config import DATA
from pipeline.features import NEWS_FEATURES

OUT = Path(__file__).resolve().parent / "out"
TREES_PER_FN = 8
TV = {"spy": "AMEX:SPY", "vix": "CBOE:VIX", "tnx": "TVC:US10Y", "oil": "NYMEX:CL1!",
      "dxy": "TVC:DXY", "gold": "COMEX:GC1!"}


def _split_boundary(value: float) -> tuple[float, bool]:
    """Model inputs are float32. Represent their rounding boundary in Pine's float64."""
    upper = np.float32(value)
    lower = np.nextafter(upper, np.float32(-np.inf))
    halfway = (float(lower) + float(upper)) / 2
    return halfway, np.float32(halfway) == lower


def _tree_expr(node: dict) -> str:
    if "leaf" in node:
        return repr(float(np.float32(node["leaf"])))
    kids = {c["nodeid"]: c for c in node["children"]}
    feature = "f_" + node["split"]
    threshold, tie_goes_left = _split_boundary(node["split_condition"])
    cmp = "<=" if tie_goes_left else "<"
    missing_left = str(node["missing"] == node["yes"]).lower()
    left = _tree_expr(kids[node["yes"]])
    right = _tree_expr(kids[node["no"]])
    # Pine rounds operands in comparisons. Scale the difference before comparing it to zero.
    return f"((na({feature}) ? {missing_left} : ({feature} - ({threshold!r})) * 1e12 {cmp} 0) ? {left} : {right})"


def _run_tree(node: dict, row: dict) -> float:
    while "leaf" not in node:
        value = row[node["split"]]
        if pd.isna(value):
            branch = node["missing"]
        else:
            boundary, tie_goes_left = _split_boundary(node["split_condition"])
            delta = round((value - boundary) * 1e12, 9)
            branch = node["yes" if delta < 0 or (tie_goes_left and delta == 0) else "no"]
        node = next(child for child in node["children"] if child["nodeid"] == branch)
    return float(np.float32(node["leaf"]))


def _model_parts(model):
    booster = model.clf.get_booster()
    trees = [json.loads(tree) for tree in booster.get_dump(dump_format="json")]
    config = json.loads(booster.save_config())
    score = float(config["learner"]["learner_model_param"]["base_score"].strip("[]"))
    return trees, math.log(score / (1 - score)), getattr(model, "calibration", (1.0, 0.0))


PINE_HEADER = """//@version=6
// Market Signal Lab {model_version}. Generated from the saved Python XGBoost model.
// {n_trees} trees. Input bars use the chart's adjustment setting.
// News snapshot for {asof} ({news_source}). Other sessions use zero news features.
indicator("Market Signal Lab {model_version}", shorttitle="MSL {model_version}", overlay=false, precision=6, max_labels_count=300, max_lines_count=500)

if not timeframe.isdaily or timeframe.multiplier != 1
    runtime.error("Use a daily (1D) chart")
{ticker_guard}

// pandas .ewm(alpha, adjust=False) seeded with the first value (matches training exactly)
pd_ewm(float src, float alpha) =>
    var float s = na
    s := na(s) ? src : na(src) ? s : alpha * src + (1 - alpha) * s
    s

c = close
f_ret_1 = c / c[1] - 1
f_ret_5 = c / c[5] - 1
f_ret_10 = c / c[10] - 1
f_ret_20 = c / c[20] - 1
f_vol_20 = ta.stdev(f_ret_1, 20, false)
d = c - c[1]
up = pd_ewm(na(d) ? na : math.max(d, 0), 1.0 / 14)
dn = pd_ewm(na(d) ? na : math.max(-d, 0), 1.0 / 14)
f_rsi_14 = dn == 0 ? na : 100 - 100 / (1 + up / dn)
macdn = (pd_ewm(c, 2.0 / 13) - pd_ewm(c, 2.0 / 27)) / c
f_macd = macdn
f_macd_hist = macdn - pd_ewm(macdn, 2.0 / 10)
f_dist_sma20 = c / ta.sma(c, 20) - 1
f_dist_sma50 = c / ta.sma(c, 50) - 1
f_volume_z20 = (volume - ta.sma(volume, 20)) / ta.stdev(volume, 20, false)
f_hl_range = (high - low) / c
f_gap = open / c[1] - 1
f_dow = float(dayofweek(time) - 2)   // pandas: Monday = 0

spy = request.security("{spy}", "D", close, gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_off)
vix = request.security("{vix}", "D", close, gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_off)
tnx = request.security("{tnx}", "D", close, gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_off)
oil = request.security("{oil}", "D", close, gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_off)
dxy = request.security("{dxy}", "D", close, gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_off)
gold = request.security("{gold}", "D", close, gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_off)
f_vix = vix
f_vix_chg_5 = vix - vix[5]
f_tnx_chg_5 = tnx - tnx[5]
f_oil_ret_5 = oil / oil[5] - 1
f_dxy_ret_5 = dxy / dxy[5] - 1
f_gold_ret_5 = gold / gold[5] - 1
f_spy_ret_1 = spy / spy[1] - 1
f_spy_ret_5 = spy / spy[5] - 1
f_rel_spy_5 = f_ret_5 - f_spy_ret_5
"""



SIGNALS = """
// ---- BUY / SELL signals + next-day range -------------------------------------------------------
// Signals fire only on CLOSED bars when the model is confident: |raw score - 0.5| >= threshold.
// Default threshold = 90th percentile of confidence on 2021-2022 walk-forward predictions (fixed in advance;
// the paper trader applies the same threshold to a larger 300-tree model, so its trades can differ). Range = close +/- k x ATR(14): the typical next-day move, NOT a forecast
// of direction. TP/SL lines are a display aid (+/- k x ATR); the tested rule is enter next open, exit at close.
confThr   = input.float(__THR__, "Confidence threshold |raw score-0.5|", minval=0.0, maxval=0.5, step=0.005)
atrLen    = input.int(14, "ATR length", minval=1)
rangeMult = input.float(1.0, "Range / target (x ATR)", minval=0.1, step=0.25)
showRange = input.bool(true, "Show next-day range band on price")
atrV   = ta.atr(atrLen)
buySig  = barstate.isconfirmed and pRaw >= 0.5 + confThr
sellSig = barstate.isconfirmed and pRaw <= 0.5 - confThr
hiR = close + rangeMult * atrV
loR = close - rangeMult * atrV
pHi = plot(showRange ? hiR : na, "Range high (+ATR)", color.new(color.gray, 55), 1, force_overlay=true)
pLo = plot(showRange ? loR : na, "Range low (-ATR)", color.new(color.gray, 55), 1, force_overlay=true)
fill(pHi, pLo, buySig ? color.new(color.teal, 78) : sellSig ? color.new(color.red, 78) : color.new(color.gray, 93), "Next-day range")
plotshape(buySig, "BUY", shape.triangleup, location.belowbar, color.teal, text="BUY", textcolor=color.teal, size=size.small, force_overlay=true)
plotshape(sellSig, "SELL", shape.triangledown, location.abovebar, color.red, text="SELL", textcolor=color.red, size=size.small, force_overlay=true)
if buySig or sellSig
    dir = buySig ? 1 : -1
    tpPx = close + dir * rangeMult * atrV
    slPx = close - dir * rangeMult * atrV
    line.new(bar_index, tpPx, bar_index + 1, tpPx, color=color.teal, width=2, force_overlay=true)
    line.new(bar_index, slPx, bar_index + 1, slPx, color=color.red, width=2, style=line.style_dashed, force_overlay=true)
    label.new(bar_index, buySig ? low - atrV * 0.6 : high + atrV * 0.6, (buySig ? "BUY " : "SELL ") + str.tostring(pRaw, "0.00") + " · TP " + str.tostring(tpPx, format.mintick) + "  SL " + str.tostring(slPx, format.mintick), style=buySig ? label.style_label_up : label.style_label_down, color=buySig ? color.new(color.teal, 10) : color.new(color.red, 10), textcolor=color.white, size=size.tiny, force_overlay=true)
alertcondition(buySig, "MSL BUY", "Market Signal Lab: BUY signal (P(up) above threshold)")
alertcondition(sellSig, "MSL SELL", "Market Signal Lab: SELL signal (P(up) below threshold)")
"""


def _confidence_threshold() -> float:
    try:
        root = Path(__file__).resolve().parent.parent
        m = json.loads((root / "frontend" / "public" / "snapshot" / "metrics.json").read_text())
        return float(m["confidence"]["threshold"])
    except Exception:
        return 0.149


def to_pine(trees: list[dict], base_margin: float, news: dict, manifest: dict,
            calibration: tuple[float, float] = (1.0, 0.0)) -> str:
    ticker = manifest["ticker"]
    guard = "" if ticker is None else f'if syminfo.ticker != "{ticker}"\n    runtime.error("Use the {ticker} chart")'
    out = [PINE_HEADER.format(**manifest, **TV, ticker_guard=guard)]
    year, month, day = map(int, manifest["asof"].split("-"))
    out.append(f"newsOn = year == {year} and month == {month} and dayofmonth == {day}")
    for feature in NEWS_FEATURES:
        out.append(f"float f_{feature} = 0.0")

    nonzero = {ticker: {f: v for f, v in values.items() if v} for ticker, values in news.items()}
    nonzero = {ticker: values for ticker, values in nonzero.items() if values}
    if nonzero:
        out.extend(["if newsOn", "    switch syminfo.ticker"])
        for ticker, values in sorted(nonzero.items()):
            out.append(f'        "{ticker}" =>')
            out.extend(f"            f_{feature} := {value!r}" for feature, value in values.items())

    function_names = []
    for i in range(0, len(trees), TREES_PER_FN):
        name = f"trees_{i // TREES_PER_FN}"
        function_names.append(name)
        out.extend(["", f"{name}() =>", "    float s = 0.0"])
        out.extend(f"    s += {_tree_expr(tree)}" for tree in trees[i:i + TREES_PER_FN])
        out.append("    s")
    out.append(f"float margin = {base_margin!r}")
    out.extend(f"margin += {name}()" for name in function_names)
    out.extend([
        "pRaw = 1 / (1 + math.exp(-margin))   // uncalibrated score: the BUY/SELL rule uses this",
        f"p = 1 / (1 + math.exp(-({calibration[0]!r} * margin + {calibration[1]!r})))   // calibrated P(up)",
        'plot(barstate.isconfirmed ? p : na, "P(up)", p >= 0.5 ? color.teal : color.red, 2)',
        'hline(0.5, "50%", color.gray, hline.style_dashed)',
    ])
    out.append(SIGNALS.replace("__THR__", repr(round(_confidence_threshold(), 4))))
    return "\n".join(out) + "\n"


def render(model, rows: pd.DataFrame, version: str, ticker: str | None, source: str, *, verify: bool = False) -> dict:
    asof = rows.date.max()
    latest = rows[rows.date.eq(asof)].set_index("ticker")
    if ticker:
        latest = latest.loc[[ticker]]
    news = latest[NEWS_FEATURES].fillna(0.0).astype(float).to_dict("index")
    trees, base_margin, calibration = _model_parts(model)
    manifest = {
        "model_version": version, "asof": asof.strftime("%Y-%m-%d"), "n_trees": len(trees),
        "ticker": ticker, "features": model.features, "news_source": source, "tv_symbols": TV,
        "p_up": float(model.predict_proba(latest)[0]) if ticker else None,
    }
    if verify:
        from pine.parity import check
        manifest["parity"] = check(model, trees, base_margin, rows, ticker or "AAPL", calibration)
    code = to_pine(trees, base_margin, news, manifest, calibration)
    manifest["code_chars"] = len(code)
    return {"code": code, "manifest": manifest}


def write_export(output: dict, folder: Path, filename: str, manifest_name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in [(filename, output["code"]), (manifest_name, json.dumps(output["manifest"], indent=2) + "\n")]:
        target = folder / name
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(data)
        temp.replace(target)


def generate(ticker: str = "AAPL", *, live_news: bool = True) -> dict:
    from backend.app.state import load_state
    from backend.app.today import prediction_inputs
    state = load_state()
    if ticker not in state.tickers():
        raise ValueError(f"unknown ticker {ticker}")
    model = state.models["price_news"]
    if live_news:
        _, rows, _, source = prediction_inputs(state, [ticker], refresh=True)
        output = render(model, rows, state.model_version, ticker, source)
    else:
        asof, _, _, source = prediction_inputs(state, [ticker], refresh=False)
        history = state.features[state.features.date.le(asof)]
        output = render(model, history, state.model_version, ticker, source, verify=True)
    write_export(output, OUT, f"{ticker}.pine", f"{ticker}.json")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--no-live-news", action="store_true")
    args = parser.parse_args()
    output = generate(args.ticker.upper(), live_news=not args.no_live_news)
    print(json.dumps(output["manifest"], indent=2))
