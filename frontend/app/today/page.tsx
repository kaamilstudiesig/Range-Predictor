"use client";

import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import Link from "next/link";
import { useState } from "react";
import { api } from "@/lib/api";
import { Empty, ErrorState, Heading, Label, Loading, models, Panel, pct, readable, useToday } from "@/components/shared";

const columns = [
  { key: "ticker", title: "Ticker" },
  { key: "probability", title: "P(up)" },
  { key: "direction", title: "Direction" },
  { key: "drivers", title: "SHAP drivers" },
  { key: "headlines", title: "Latest headlines" },
] as const;
type SortKey = "confidence" | "ticker" | "probability" | "direction";
const sortable = (key: typeof columns[number]["key"]): key is Exclude<SortKey, "confidence"> =>
  key === "ticker" || key === "probability" || key === "direction";

export default function TodayPage() {
  const result = useToday();
  const [sort, setSort] = useState<{ key: SortKey; descending: boolean }>({ key: "confidence", descending: true });
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const run = async () => {
    setPending(true);
    setError("");
    try { await api.today(); }
    catch (err) { setError(err instanceof Error ? err.message : "Prediction request failed."); }
    finally { setPending(false); }
  };
  const rows = [...(result?.predictions ?? [])].sort((a, b) => {
    const comparison = sort.key === "ticker" ? a.ticker.localeCompare(b.ticker)
      : sort.key === "direction" ? a.direction.localeCompare(b.direction)
      : sort.key === "probability" ? a.p_up - b.p_up
      : Math.abs(a.p_up - .5) - Math.abs(b.p_up - .5);
    return sort.descending ? -comparison : comparison;
  });
  const scale = Math.max(0, ...rows.flatMap(({ drivers }) => drivers.map(({ contribution }) => Math.abs(contribution)))) || 1;
  return <>
    <Heading title="Today" description="Morning direction calls for the next close relative to the previous close." actions={
      <Button disabled={pending} onClick={run}>{pending ? "Running prediction…" : "Run morning prediction"}</Button>
    } />
    {error && <ErrorState message={error} retry={run} />}
    <Panel title="Morning predictions" description={result && `Target ${result.target_date} · As of ${result.asof} · ${models[result.model]}${result.news_training_source === "none" && result.model === "price_news" ? " (placeholder)" : ""}${result.model_version ? ` · ${result.model_version}` : ""}${result.data_source === "saved" ? " · Saved market data" : ""}`}>
      {pending ? <Loading label="Running inference" className="h-52 w-full" /> : rows.length ? <Table scrollLabel="Scrollable morning predictions" className="today-table">
        <TableHeader><TableRow>{columns.map(({ key, title }) => <TableHead key={key} scope="col" aria-sort={sort.key === key ? sort.descending ? "descending" : "ascending" : undefined}>
          {sortable(key) ? <Button variant="ghost" onClick={() => setSort({ key, descending: sort.key === key ? !sort.descending : key === "probability" })}>
            {title}{sort.key === key && (sort.descending ? " ↓" : " ↑")}
          </Button> : title}
        </TableHead>)}</TableRow></TableHeader>
        <TableBody>{rows.map((row) => <TableRow key={row.ticker}>
          <TableCell><Link href={`/ticker/${encodeURIComponent(row.ticker)}`}>{row.ticker}</Link></TableCell>
          <TableCell className="probability">{pct(row.p_up, 2)}<Progress value={row.p_up * 100} aria-label={`${row.ticker} probability of closing up`} className="h-1.5" /></TableCell>
          <TableCell className={row.direction === "up" ? "positive" : "negative"}>{row.direction === "up" ? "▲ Up" : "▼ Down"}</TableCell>
          <TableCell><div className="drivers">{row.drivers.map(({ feature, contribution }) => {
            const width = 50 * Math.abs(contribution) / scale;
            return <div key={feature}>
              <div className="between"><span>{readable(feature)}</span><span>{contribution > 0 ? "+" : ""}{contribution.toFixed(3)}</span></div>
              <div className="driver-track" aria-hidden><span className={contribution < 0 ? "loss" : ""} style={{ width: `${width}%`, left: `${contribution < 0 ? 50 - width : 50}%` }} /></div>
            </div>;
          })}{!row.drivers.length && "No drivers available."}</div></TableCell>
          <TableCell>{row.news.length ? <ul className="news-list">{[...row.news].sort((a, b) => b.published.localeCompare(a.published)).map((article) => <li key={article.published + article.title}>
            <div>{article.title}</div><Label category={article.category} sentiment={article.sentiment} />
          </li>)}</ul> : <span className="muted">No recent headlines.</span>}</TableCell>
        </TableRow>)}</TableBody>
      </Table> : <Empty>{result ? "No predictions returned." : "Run the morning prediction to load confidence, drivers, and headlines."}</Empty>}
    </Panel>
  </>;
}
