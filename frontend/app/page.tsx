"use client";

import { BentoGrid } from "@/components/ui/bento-grid";
import { MetricNumber } from "@/components/metric-number";
import { Card } from "@/components/ui/card";
import Link from "next/link";
import { useState } from "react";
import { api } from "@/lib/api";
import { AccuracyChart, ChartKey } from "@/components/charts";
import { ConfidenceFilter, confidenceThreshold, isHighConfidence } from "@/components/confidence-filter";
import { count, dollars, Empty, ErrorState, Heading, Loading, Panel, pct, useRequest, useToday } from "@/components/shared";

const series = [
  { key: "price_news", label: "Price + news", color: "var(--accent)" },
  { key: "price", label: "Price only", color: "var(--series)" },
  { key: "always_up", label: "Always up", color: "var(--baseline)", dashed: true },
];
const baselineNames = { always_up: "Always up", momentum_1d: "1-day momentum", random: "Random" };

export default function Overview() {
  const [high, setHigh] = useState(false);
  const metrics = useRequest(api.metrics);
  const universe = useRequest(api.tickers);
  const health = useRequest(api.health);
  const data = metrics.data;
  const placeholder = data?.news_source === "none" || health.data?.evaluation_has_news === false;
  const best = data && (Object.keys(data.baselines) as (keyof typeof baselineNames)[]).reduce((a, b) => data.baselines[a] >= data.baselines[b] ? a : b);
  const points = data ? (data.models.price_news.accuracy - data.models.price.accuracy) * 100 : 0;
  const difference = Math.abs(points).toFixed(1);
  const baselineGap = data && best ? (data.models.price_news.accuracy - data.baselines[best]) * 100 : undefined;
  const latest = useToday();
  const probabilities = new Map(latest?.predictions.map(({ ticker, p_up, p_raw }) => [ticker, p_raw ?? p_up]));
  const threshold = confidenceThreshold(data);
  const quotes = universe.data?.filter(({ ticker }) => {
    const probability = probabilities.get(ticker);
    return !high || (probability !== undefined && isHighConfidence(probability, threshold));
  });
  const confidence = data?.confidence;
  const percent = (value: number) => <MetricNumber value={value * 100} decimals={1} suffix="%" />;
  const values = [
    { label: "Price + news", detail: placeholder ? "Placeholder" : undefined, value: data && percent(data.models.price_news.accuracy), loading: metrics.loading },
    { label: "Price only", value: data && percent(data.models.price.accuracy), loading: metrics.loading },
    { label: "Best baseline", value: data && best && percent(data.baselines[best]), loading: metrics.loading, detail: best && baselineNames[best] },
    { label: "Tickers covered", value: universe.data && <MetricNumber value={universe.data.length} />, loading: universe.loading },
    { label: "Data through", value: health.data?.data_through, loading: health.loading },
  ];
  return <>
    <Heading title="Overview" description="Next-day stock direction and walk-forward model performance."
      actions={<ConfidenceFilter high={high} onChange={setHigh} />} />
    <BentoGrid className="kpis auto-rows-auto">{values.map(({ label, value, detail, loading }) =>
      <Card className="kpi" key={label}><span>{label}</span>{loading
        ? <Loading label={`Loading ${label.toLowerCase()}`} className="mt-2 h-7 w-20" />
        : <strong>{value ?? "—"}</strong>}{detail && <span>{detail}</span>}</Card>)}
      {confidence && <>
        <Card className="kpi"><span>High-confidence coverage</span><strong>{percent(confidence.coverage)}</strong><span>{count(confidence.n)} evaluated calls</span></Card>
        <Card className="kpi"><span>High-confidence accuracy</span><strong>{confidence.accuracy == null ? "—" : percent(confidence.accuracy)}</strong>
          {confidence.always_up_same_rows != null && <span>Always up on the same calls · {pct(confidence.always_up_same_rows)}</span>}</Card>
      </>}
      {metrics.loading ? <Card className="verdict"><Loading label="Loading model verdict" className="h-5 w-3/4" /></Card> : data && <Card className="verdict">
        <p>{placeholder ? "Placeholder comparison. All training news features were zero. Labelled headlines are required to measure the effect of news." : <>{Number(difference) === 0 ? "Price + news and price only are tied to one decimal place." : points > 0
          ? `News features add +${difference} pts over price-only.` : `News features reduce accuracy by ${difference} pts versus price-only.`}
          {baselineGap !== undefined && best && (Number(Math.abs(baselineGap).toFixed(1)) === 0 ? ` Price + news ties ${baselineNames[best].toLowerCase()} to one decimal place.` : ` Price + news is ${Math.abs(baselineGap).toFixed(1)} pts ${baselineGap > 0 ? "above" : "below"} ${baselineNames[best].toLowerCase()}.`)}
        </>}</p></Card>}
    </BentoGrid>
    {health.error && <ErrorState message={health.error} retry={health.retry} />}
    <Panel title="Walk-forward accuracy" description={data && `Out-of-sample folds · ${data.period.start} to ${data.period.end}`}>
      {metrics.error ? <ErrorState message={metrics.error} retry={metrics.retry} /> : data ? <>
        <ChartKey series={placeholder ? [{ ...series[0], label: "Price + news (placeholder)" }, ...series.slice(1)] : series} />
        <AccuracyChart data={data.by_fold.map((fold) => ({ ...fold, date: fold.start }))} series={placeholder ? [{ ...series[0], label: "Price + news (placeholder)" }, ...series.slice(1)] : series} />

      </> : <Loading label="Loading walk-forward metrics" className="chart w-full" />}
    </Panel>
    <Panel title="Ticker universe" description={latest && `Loaded probabilities target ${latest.target_date}`}>
      {universe.error ? <ErrorState message={universe.error} retry={universe.retry} /> : universe.loading ? <Loading label="Loading tickers" className="h-44 w-full" /> : !quotes?.length
        ? <Empty>{high ? latest ? "No high-confidence calls." : "No recent calls loaded. See Today for predictions." : "No tickers available."}</Empty>
        : <div className="ticker-grid">{quotes.map((quote) => {
          const probability = probabilities.get(quote.ticker);
          return <Link className="ticker-card" key={quote.ticker} href={`/ticker/${encodeURIComponent(quote.ticker)}`}>
            <header><strong>{quote.ticker}</strong></header>
            <p>{quote.sector}</p>
            <div className="quote"><span>{Number.isFinite(quote.last_close) ? dollars(quote.last_close) : "—"}</span><span className={(quote.chg_1d ?? 0) > 0 ? "positive" : (quote.chg_1d ?? 0) < 0 ? "negative" : "muted"}>{(quote.chg_1d ?? 0) > 0 ? "▲ " : (quote.chg_1d ?? 0) < 0 ? "▼ " : ""}{pct(quote.chg_1d, 2)}</span></div>
            {probability !== undefined && <p>P(up) {pct(probability)}</p>}
          </Link>;
        })}</div>}
    </Panel>
  </>;
}
