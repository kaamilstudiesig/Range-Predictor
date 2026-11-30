"use client";

import { CandlestickSeries, ColorType, createChart, createSeriesMarkers } from "lightweight-charts";
import { useEffect, useRef } from "react";
import type { History } from "@/lib/api";
import { dollars, pct } from "./shared";

export function Candles({ data }: { data: History }) {
  const host = useRef<HTMLDivElement>(null);
  const caption = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const node = host.current;
    if (!node) return;
    const theme = window.matchMedia("(prefers-color-scheme: light)");
    const colors = () => {
      const css = getComputedStyle(node);
      const get = (variable: string) => css.getPropertyValue(variable).trim();
      return { ink: get("--ink"), panel: get("--panel"), grid: get("--border"), up: get("--up"), down: get("--down") };
    };
    const chart = createChart(node, { autoSize: true, layout: { attributionLogo: false }, timeScale: { timeVisible: false } });
    const series = chart.addSeries(CandlestickSeries);
    const predictions = new Map(data.predictions.map((row) => [row.date, row]));
    const markers = createSeriesMarkers(series, []);
    function applyTheme() {
      const { ink, panel, grid, up, down } = colors();
      chart.applyOptions({
        layout: { background: { type: ColorType.Solid, color: panel }, textColor: ink },
        grid: { vertLines: { color: grid }, horzLines: { color: grid } },
        rightPriceScale: { borderColor: grid }, timeScale: { borderColor: grid },
      });
      series.applyOptions({ upColor: up, downColor: down, wickUpColor: up, wickDownColor: down, borderVisible: false });
      markers.setMarkers(data.bars.flatMap(({ date }) => {
        const prediction = predictions.get(date);
        if (!prediction) return [];
        return [{ time: date, position: prediction.pred ? "belowBar" : "aboveBar", color: prediction.pred ? up : down,
          shape: "circle" as const, size: 0, text: prediction.pred ? (prediction.correct ? "▲" : "△") : (prediction.correct ? "▼" : "▽") }];
      }));
    }
    series.setData(data.bars.map(({ date, open, high, low, close }) => ({ time: date, open, high, low, close })));
    applyTheme();
    theme.addEventListener("change", applyTheme);
    chart.timeScale().fitContent();
    const bars = new Map(data.bars.map((bar) => [bar.date, bar]));
    const show = (date?: string) => {
      const bar = (date && bars.get(date)) || data.bars.at(-1);
      if (!bar || !caption.current) return;
      const call = predictions.get(bar.date);
      caption.current.textContent = `${bar.date} · O ${dollars(bar.open)} · H ${dollars(bar.high)} · L ${dollars(bar.low)} · C ${dollars(bar.close)}${call ? ` · P(up) ${pct(call.p_up, 2)} · ${call.correct ? "Correct" : "Wrong"}` : ""}`;
    };
    show();
    chart.subscribeCrosshairMove(({ time }) => show(typeof time === "string" ? time : undefined));
    return () => { theme.removeEventListener("change", applyTheme); chart.remove(); };
  }, [data]);

  return <><div ref={caption} className="muted candle-caption" /><div className="candles" ref={host} role="img" aria-label="Daily candlestick prices and out-of-sample predictions" /></>;
}
