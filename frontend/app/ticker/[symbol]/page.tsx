"use client";

import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useParams } from "next/navigation";
import { useCallback, useMemo, useState } from "react";
import { api, isStatic, type Model } from "@/lib/api";
import { Candles } from "@/components/candles";
import { AccuracyChart } from "@/components/charts";
import { ConfidenceFilter, confidenceThreshold, isHighConfidence } from "@/components/confidence-filter";
import { Empty, ErrorState, Heading, Label, Loading, models, Panel, useRequest } from "@/components/shared";

const ranges = ["3M", "1Y", "All"] as const;
const series = [{ key: "accuracy", label: "20-day accuracy", color: "var(--accent)" }];

export default function TickerPage() {
  const { symbol } = useParams<{ symbol: string }>();
  const ticker = symbol.toUpperCase();
  const [range, setRange] = useState<(typeof ranges)[number]>("All");
  const [model, setModel] = useState<Model>("price_news");
  const [high, setHigh] = useState(false);
  const health = useRequest(api.health);
  const metrics = useRequest(api.metrics);
  const end = health.data?.data_through;
  const start = end && (() => {
    if (range === "All") return "1900-01-01";
    const date = new Date(end);
    const day = date.getUTCDate();
    date.setUTCDate(1);
    date.setUTCMonth(date.getUTCMonth() - (range === "3M" ? 3 : 12));
    const last = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + 1, 0)).getUTCDate();
    date.setUTCDate(Math.min(day, last));
    return date.toISOString().slice(0, 10);
  })();
  const loadHistory = useCallback(() => start && end ? api.history(ticker, start, end, model) : Promise.resolve(undefined), [ticker, start, end, model]);
  const loadNews = useCallback(() => start && end ? api.news(ticker, start, end) : Promise.resolve(undefined), [ticker, start, end]);
  const history = useRequest(loadHistory);
  const headlines = useRequest(loadNews);
  const threshold = high ? confidenceThreshold(metrics.data) : undefined;
  const prices = useMemo(() => {
    const data = history.data;
    if (!data) return undefined;
    return { ...data, bars: [...data.bars].sort((a, b) => a.date.localeCompare(b.date)),
      predictions: data.predictions.filter(({ p_up }) => threshold === undefined || isHighConfidence(p_up, threshold))
        .sort((a, b) => a.date.localeCompare(b.date)) };
  }, [history.data, threshold]);
  const predictions = prices?.predictions ?? [];
  const accuracy = predictions.slice(19).map(({ date }, index) => ({
    date, accuracy: predictions.slice(index, index + 20).filter(({ correct }) => correct).length / 20,
  }));
  return <Tabs value={range} onValueChange={(value) => setRange(value as typeof range)} className="contents">
    <Heading title={ticker} description={model === "price_news" && health.data?.evaluation_has_news === false
      ? "Price + news predictions are placeholders with all historical news features set to zero."
      : `Daily prices, out-of-sample calls, and headline history.${isStatic ? ` ${models[model]} snapshot.` : ""}`} actions={<div className="controls">
      <TabsList aria-label="Price history range" className="filter-tabs">{ranges.map((item) =>
        <TabsTrigger key={item} value={item}>{item}</TabsTrigger>)}</TabsList>
      {!isStatic && <ToggleGroup type="single" value={model} onValueChange={(value) => { if (value) setModel(value as Model); }} aria-label="Prediction model" variant="outline">
        {Object.entries(models).map(([key, label]) => <ToggleGroupItem key={key} value={key} className="min-h-11">{label}</ToggleGroupItem>)}
      </ToggleGroup>}
      <ConfidenceFilter high={high} onChange={setHigh} />
    </div>} />
    {health.error && <ErrorState message={health.error} retry={health.retry} />}
    {ranges.map((item) => <TabsContent key={item} hidden={item !== range} value={item} className="ticker-tab">
      {item === range && <>
        <div className="split">
          <Panel title="Price & predictions" description="▲ Up · ▼ Down · Hollow markers indicate wrong calls.">
            {history.error ? <ErrorState message={history.error} retry={history.retry} /> : prices?.bars.length
              ? <><Candles data={prices} />{!predictions.length && <Empty>{high ? "No high-confidence calls in this range." : "No walk-forward predictions in this range."}</Empty>}</>
              : health.loading || history.loading ? <Loading label="Loading prices" className="h-72 w-full" /> : <Empty>{end ? "No prices in this range." : "Price history is unavailable."}</Empty>}
          </Panel>
          <Panel title="Headlines">
            {headlines.error ? <ErrorState message={headlines.error} retry={headlines.retry} /> : headlines.data?.length
              ? <ul className="news-list">{headlines.data.map((item) => <li key={item.id}>
                <time dateTime={item.date}>{item.date}</time><div>{item.title}</div><Label category={item.category} sentiment={item.sentiment} />
              </li>)}</ul> : health.loading || headlines.loading ? <Loading label="Loading headlines" className="h-52 w-full" /> : <Empty>{end ? "No headlines in this range." : "Headlines are unavailable."}</Empty>}
          </Panel>
        </div>
        <Panel title={high ? "Rolling 20-call accuracy" : "Rolling 20-day accuracy"} description={high ? "Share of correct calls over the latest 20 high-confidence predictions." : "Share of correct calls over the latest 20 predicted trading days."}>
          {health.loading || history.loading ? <Loading label="Loading rolling accuracy" /> : accuracy.length ? <AccuracyChart data={accuracy} series={high ? [{ ...series[0], label: "20-call accuracy" }] : series} /> : <Empty>{high ? "At least 20 high-confidence calls are needed." : "At least 20 predicted trading days are needed."}</Empty>}
        </Panel>
      </>}
    </TabsContent>)}
  </Tabs>;
}
