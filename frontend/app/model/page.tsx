"use client";

import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Button } from "@/components/ui/button";
import { useState } from "react";
import Link from "next/link";
import { LiveModels } from "@/components/live-models";
import { api, isMock } from "@/lib/api";
import { ChartKey, Distribution } from "@/components/charts";
import { count, Empty, ErrorState, Heading, Loading, Panel, pct, readable, useRequest } from "@/components/shared";

const groups = [
  { key: "price", label: "Price", color: "var(--series)" },
  { key: "macro", label: "Macro", color: "var(--baseline)" },
  { key: "news", label: "News", color: "var(--accent)" },
];

function featureColor(feature: string) {
  if (/^(news|has_news|n_news|n_headlines|sent_|sentiment|cat_)/.test(feature)) return groups[2].color;
  if (/^(macro|spy|vix|tnx|oil|dxy|gold)/.test(feature)) return groups[1].color;
  return groups[0].color;
}

const columns = [
  { key: "ticker", title: "Ticker" }, { key: "price", title: "Price only" },
  { key: "price_news", title: "Price + news" }, { key: "n", title: "Predictions" },
] as const;
type SortKey = typeof columns[number]["key"];

export default function ModelPage() {
  const metrics = useRequest(api.metrics);
  const [sort, setSort] = useState<{ key: SortKey; descending: boolean }>({ key: "price_news", descending: true });
  const data = metrics.data;
  const features = [...(data?.feature_importance.price_news ?? [])].sort((a, b) => b.gain - a.gain).slice(0, 20);
  const rows = [...(data?.by_ticker ?? [])].sort((a, b) => {
    const difference = sort.key === "ticker" ? a.ticker.localeCompare(b.ticker) : a[sort.key] - b[sort.key];
    return (sort.descending ? -difference : difference) || a.ticker.localeCompare(b.ticker);
  });
  const placeholder = data?.news_source === "none";
  const distill = data?.distill;
  const peak = Math.max(1, ...(distill?.confusion.flat() ?? []));
  return <>
    <Heading title="Model" description="Feature gain, headline categories, and out-of-sample accuracy by ticker." />
    {metrics.error ? <ErrorState message={metrics.error} retry={metrics.retry} /> : !data ? <Loading label="Loading model metrics" className="h-72 w-full" /> : <>
      <div className="split model-split">
        <Panel title="Feature importance" description={placeholder ? "Placeholder model trained with all news features set to zero." : "Top 20 features by gain in the price + news model."}>
          <ChartKey series={groups} />
          <Distribution kind="gain" rows={features.map(({ feature, gain }) => ({ label: feature, value: gain, color: featureColor(feature) }))} />
        </Panel>
        <div className="panel-stack">
          <Panel title="News label distribution" description="Headline counts by assigned category.">
            {placeholder ? <Empty>Awaiting labelled headlines.</Empty> : <Distribution kind="count" rows={data.label_distribution.map(({ category, count }) => ({ label: category, value: count, color: "var(--accent)" }))} />}
          </Panel>
          <Panel title="Teacher & student distillation" description={distill ? `${count(distill.n_test)} test examples` : undefined}>
            {distill ? <>
              <Table>
                <TableHeader><TableRow><TableHead>Model</TableHead><TableHead>Accuracy</TableHead><TableHead>Macro-F1</TableHead></TableRow></TableHeader>
                <TableBody><TableRow><TableHead scope="row">Qwen teacher</TableHead><TableCell colSpan={2} className="muted">Metrics unavailable</TableCell></TableRow>
                  <TableRow><TableHead scope="row">FinBERT student</TableHead><TableCell>{pct(distill.accuracy, 2)}</TableCell><TableCell>{pct(distill.macro_f1, 2)}</TableCell></TableRow></TableBody>
              </Table>
              <Table scrollLabel="Scrollable student confusion matrix" className="matrix">
                <caption>Confusion matrix · Actual rows, predicted columns</caption>
                <TableHeader><TableRow><TableHead scope="col">Actual / predicted</TableHead>{distill.labels.map((label) => <TableHead key={label} scope="col">{readable(label)}</TableHead>)}</TableRow></TableHeader>
                <TableBody>{distill.labels.map((label, i) => <TableRow key={label}><TableHead scope="row">{readable(label)}</TableHead>
                  {distill.labels.map((predicted, j) => {
                    const value = distill.confusion[i]?.[j];
                    return <TableCell key={predicted} style={{ background: `color-mix(in srgb, var(--accent) ${(value ?? 0) / peak * 37}%, var(--panel))` }}>{value === undefined ? "—" : count(value)}</TableCell>;
                  })}
                </TableRow>)}</TableBody>
              </Table>
            </> : <Empty>Awaiting GPU run. Distillation results will appear here when available.</Empty>}
          </Panel>
        </div>
      </div>
      <Panel title="Per-ticker accuracy" description={`Evaluation period ${data.period.start} to ${data.period.end}`}>
        {rows.length ? <Table scrollLabel="Scrollable per-ticker accuracy">
          <TableHeader><TableRow>{columns.map(({ key, title }) => <TableHead key={key} scope="col" aria-sort={sort.key === key ? sort.descending ? "descending" : "ascending" : undefined}>
            <Button variant="ghost" onClick={() => setSort({ key, descending: sort.key === key ? !sort.descending : key !== "ticker" })}>
              {placeholder && key === "price_news" ? "Price + news (placeholder)" : title}{sort.key === key && (sort.descending ? " ↓" : " ↑")}
            </Button>
          </TableHead>)}</TableRow></TableHeader>
          <TableBody>{rows.map((row) => <TableRow key={row.ticker}>
            <TableCell><Link href={`/ticker/${encodeURIComponent(row.ticker)}`}>{row.ticker}</Link></TableCell>
            <TableCell>{pct(row.price, 2)}</TableCell><TableCell>{pct(row.price_news, 2)}</TableCell><TableCell>{count(row.n)}</TableCell>
          </TableRow>)}</TableBody>
        </Table> : <Empty>No per-ticker metrics available.</Empty>}
      </Panel>
    </>}
    {!isMock && <LiveModels />}
  </>;
}
