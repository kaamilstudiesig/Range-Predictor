"use client";

import { Check } from "lucide-react";
import { useState } from "react";
import { StrategyCharts } from "@/components/strategy-charts";
import { count, Empty, ErrorState, Heading, Loading, Panel, pct, useRequest } from "@/components/shared";
import { BentoGrid } from "@/components/ui/bento-grid";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api, type Strategy, type StrategyPeriod, type StrategyRow } from "@/lib/api";

const periodNames = { dev: "Development", holdout: "Holdout" } as const;
type Period = keyof typeof periodNames;
type Metric = Exclude<keyof StrategyRow, "strategy">;
const columns = [
  { key: "strategy", label: "Strategy" },
  { key: "ann_ret", label: "Annualized return" },
  { key: "ann_vol", label: "Annualized volatility" },
  { key: "sharpe", label: "Sharpe" },
  { key: "t_stat", label: "t-stat" },
  { key: "max_dd", label: "Max drawdown" },
  { key: "hit", label: "Hit rate" },
  { key: "total_ret", label: "Total return" },
  { key: "n_days", label: "Trading days" },
] as const;
const kpis: Metric[] = ["ann_ret", "sharpe", "t_stat", "max_dd", "total_ret"];

function format(key: Metric, value: number | null | undefined) {
  if (value == null || !Number.isFinite(value)) return "—";
  if (key === "n_days") return count(value);
  if (key === "sharpe" || key === "t_stat") return value.toFixed(2);
  return pct(value, 2);
}

function dateRange({ start, end, equity }: StrategyPeriod) {
  const dates = equity.map(({ date }) => date).sort();
  return [start ?? dates[0], end ?? dates.at(-1)].filter(Boolean).join(" to ") || undefined;
}

function StrategyTable({ rows, period }: { rows: StrategyRow[]; period: Period }) {
  const [sort, setSort] = useState<{ key: keyof StrategyRow; descending: boolean }>({ key: "sharpe", descending: true });
  if (!rows.length) return <Empty>No strategies in this period.</Empty>;
  const sorted = [...rows].sort((a, b) => {
    if (sort.key === "strategy") return (sort.descending ? -1 : 1) * a.strategy.localeCompare(b.strategy);
    const left = a[sort.key];
    const right = b[sort.key];
    if (left == null || !Number.isFinite(left)) return right == null || !Number.isFinite(right) ? 0 : 1;
    if (right == null || !Number.isFinite(right)) return -1;
    return sort.descending ? right - left : left - right;
  });

  return <Table scrollLabel={`Scrollable ${periodNames[period].toLowerCase()} strategy results`}>
    <TableHeader><TableRow>{columns.map(({ key, label }) => <TableHead key={key} scope="col"
      aria-sort={sort.key === key ? sort.descending ? "descending" : "ascending" : undefined}>
      <Button variant="ghost" onClick={() => setSort({ key, descending: sort.key === key ? !sort.descending : key !== "strategy" })}>
        {label}{sort.key === key && (sort.descending ? " ↓" : " ↑")}
      </Button>
    </TableHead>)}</TableRow></TableHeader>
    <TableBody>{sorted.map((row) => <TableRow key={row.strategy}>{columns.map(({ key }) => key === "strategy"
      ? <TableHead key={key} scope="row">{row.strategy}</TableHead>
      : <TableCell key={key} className="tabular-nums">{format(key, row[key])}</TableCell>)}</TableRow>)}</TableBody>
  </Table>;
}

function StrategyReport({ data }: { data: Strategy }) {
  const [log, setLog] = useState(false);
  const { chosen, verdict, pass_bar, periods, notes } = data;
  const holdout = periods.holdout?.rows.find((row) => row.strategy === chosen);
  const selected = holdout ?? periods.dev?.rows.find((row) => row.strategy === chosen);
  const available = (["dev", "holdout"] as const).filter((period) => periods[period]);
  const verdictTitle = verdict === "pass" ? "Passed the strategy criteria" : verdict === "fail" ? "Fell short of the strategy criteria" : "Strategy verdict pending";

  return <>
    <Card className="verdict">
      <h2 className="flex items-center gap-2 font-semibold">
        {verdict === "pass" && <Check size={20} className="positive" aria-hidden />}{verdictTitle}
      </h2>
      {chosen && <p>{chosen}</p>}
      {selected && <p>{holdout ? "Holdout" : "Development"} results · Sharpe {format("sharpe", selected.sharpe)} · t-stat {format("t_stat", selected.t_stat)} · Total return {format("total_ret", selected.total_ret)}</p>}
      <p className="text-sm">The pass bar calls for Sharpe &gt; {pass_bar.sharpe} and t-stat &gt; {pass_bar.t_stat} at {pass_bar.cost_bp_per_side} bp per side.</p>
    </Card>
    {selected && <BentoGrid className="kpis auto-rows-auto" aria-label={`${holdout ? "Holdout" : "Development"} metrics for ${selected.strategy}`}>
      {kpis.map((key) => <Card className="kpi" key={key}>
        <span>{columns.find((column) => column.key === key)?.label}</span><strong>{format(key, selected[key])}</strong>
      </Card>)}
    </BentoGrid>}
    {available.length ? <Tabs defaultValue={periods.holdout ? "holdout" : "dev"} className="panel-stack">
      <TabsList aria-label="Strategy evaluation period" className="filter-tabs">{available.map((period) =>
        <TabsTrigger key={period} value={period}>{periodNames[period]}</TabsTrigger>)}</TabsList>
      {available.map((period) => {
        const results = periods[period]!;
        return <TabsContent key={period} value={period} className="panel-stack text-inherit">
          <StrategyCharts equity={results.equity} log={log} onLogChange={setLog} />
          <Panel title={`${periodNames[period]} strategy results`} description={dateRange(results)}>
            <StrategyTable rows={results.rows} period={period} />
          </Panel>
        </TabsContent>;
      })}
    </Tabs> : <Panel title="Evaluation periods"><Empty>No evaluation periods available.</Empty></Panel>}
    {!!notes.length && <Panel title="Notes"><ul className="list-disc space-y-1 pl-5">
      {notes.map((note, index) => <li key={index}>{note}</li>)}
    </ul></Panel>}
  </>;
}

export default function StrategyPage() {
  const report = useRequest(api.strategy);
  return <>
    <Heading title="Strategy" description={report.data?.asof ? `Strategy evaluation · As of ${report.data.asof}` : "Strategy evaluation and comparison with SPY."} />
    {report.error ? <ErrorState message={report.error} retry={report.retry} /> : report.loading
      ? <Loading label="Loading strategy report" className="h-48 w-full" />
      : report.data ? <StrategyReport data={report.data} /> : <Panel title="Strategy report"><Empty>No strategy snapshot available.</Empty></Panel>}
  </>;
}
