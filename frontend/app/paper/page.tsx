"use client";

import { useState } from "react";
import { CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";
import { count, dollars, Empty, ErrorState, Heading, Loading, Panel, pct, useRequest } from "@/components/shared";
import { BentoGrid } from "@/components/ui/bento-grid";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api, type Paper, type PaperTrade } from "@/lib/api";

const columns = [
  { key: "date", label: "Date" },
  { key: "ticker", label: "Ticker" },
  { key: "side", label: "Side" },
  { key: "entry", label: "Entry" },
  { key: "exit", label: "Exit" },
  { key: "qty", label: "Quantity" },
  { key: "pnl", label: "P&L" },
  { key: "ret", label: "Return" },
] as const;

const chartConfig = { equity: { label: "Equity", color: "var(--accent)" } };
const tickStyle = { fill: "var(--muted)", fontSize: 12 };
const axisCurrency = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", minimumFractionDigits: 0 });
const signedCurrency = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", signDisplay: "exceptZero" });

function ProfitLoss({ value }: { value: number }) {
  return <span className={value > 0 ? "positive" : value < 0 ? "negative" : undefined}>{signedCurrency.format(value)}</span>;
}

function EquityChart({ curve }: { curve: Paper["equity_curve"] }) {
  const points = [...curve].sort((a, b) => a.date.localeCompare(b.date));
  const start = points[0]?.equity ?? 0;
  const padding = Math.max(Math.abs(start) * .01, 1);

  return <Panel title="Equity curve">
    {points.length ? <ChartContainer className="chart w-full aspect-auto" config={chartConfig} role="group" aria-label="Paper trading equity over time">
      <LineChart data={points} margin={{ left: 4, right: 18, top: 12, bottom: 5 }}>
        <CartesianGrid vertical={false} stroke="var(--border)" />
        <XAxis dataKey="date" tick={tickStyle} tickLine={false} minTickGap={38} tickFormatter={(date: string) => date.slice(2)} />
        <YAxis width={88} tick={tickStyle} tickLine={false} axisLine={false} tickFormatter={axisCurrency.format}
          domain={points.length === 1 ? [start - padding, start + padding] : ["auto", "auto"]} />
        <ChartTooltip isAnimationActive={false} content={<ChartTooltipContent valueFormatter={(value) => typeof value === "number" ? dollars(value) : "—"} />} />
        <Line dataKey="equity" stroke="var(--color-equity)" strokeWidth={1.7} dot={points.length === 1} isAnimationActive={false} />
      </LineChart>
    </ChartContainer> : <Empty>No equity history yet.</Empty>}
  </Panel>;
}

function OpenPositions({ positions }: { positions: Paper["positions"] }) {
  return <Panel title="Open positions">
    {positions.length ? <Table scrollLabel="Scrollable open positions">
      <TableHeader><TableRow>
        <TableHead scope="col">Ticker</TableHead>
        <TableHead scope="col">Quantity</TableHead>
        <TableHead scope="col">Unrealized P&L</TableHead>
      </TableRow></TableHeader>
      <TableBody>{positions.map(({ ticker, qty, unrealized_pl }) => <TableRow key={ticker}>
        <TableHead scope="row">{ticker}</TableHead>
        <TableCell>{count(qty)}</TableCell>
        <TableCell><ProfitLoss value={unrealized_pl} /></TableCell>
      </TableRow>)}</TableBody>
    </Table> : <Empty>No open positions.</Empty>}
  </Panel>;
}

function TradeLog({ trades, closed }: { trades: PaperTrade[]; closed: number }) {
  const [sort, setSort] = useState<{ key: keyof PaperTrade; descending: boolean }>({ key: "date", descending: true });
  const rows = [...trades].sort((a, b) => {
    const left = a[sort.key];
    const right = b[sort.key];
    const comparison = typeof left === "number" && typeof right === "number" ? left - right : String(left).localeCompare(String(right));
    return sort.descending ? -comparison : comparison;
  });

  return <Panel title="Trade log">
    {closed === 0 ? <Empty>No trades yet. The rule only trades on its most confident calls, about 14 days a year.</Empty> : rows.length ? <Table scrollLabel="Scrollable trade log">
      <TableHeader><TableRow>{columns.map(({ key, label }) => <TableHead key={key} scope="col"
        aria-sort={sort.key === key ? sort.descending ? "descending" : "ascending" : undefined}>
        <Button variant="ghost" onClick={() => setSort({ key, descending: sort.key === key ? !sort.descending : key !== "ticker" && key !== "side" })}>
          {label}{sort.key === key && <span aria-hidden="true">{sort.descending ? "↓" : "↑"}</span>}
        </Button>
      </TableHead>)}</TableRow></TableHeader>
      <TableBody>{rows.map(({ date, ticker, side, entry, exit, qty, pnl, ret }) => <TableRow key={`${date}:${ticker}`}>
        <TableCell>{date}</TableCell>
        <TableHead scope="row">{ticker}</TableHead>
        <TableCell className="capitalize">{side}</TableCell>
        <TableCell>{dollars(entry)}</TableCell>
        <TableCell>{dollars(exit)}</TableCell>
        <TableCell>{count(qty)}</TableCell>
        <TableCell><ProfitLoss value={pnl} /></TableCell>
        <TableCell>{pct(ret, 2)}</TableCell>
      </TableRow>)}</TableBody>
    </Table> : <Empty>No trade details available.</Empty>}
  </Panel>;
}

export default function PaperPage() {
  const { data, loading, error, retry } = useRequest(api.paper);
  return <>
    <Heading title="Paper trading" description={data?.asof ? `As of ${data.asof}` : "Simulated trades and account performance."} />
    {error && <ErrorState message={error} retry={retry} />}
    {loading && <Loading label="Loading paper trading report" className="h-48 w-full" />}
    {data && <>
      <BentoGrid className="kpis" aria-label="Paper trading metrics">
        <Card className="kpi"><span>Equity</span><strong>{dollars(data.equity)}</strong></Card>
        <Card className="kpi"><span>Total P&L</span><strong><ProfitLoss value={data.total_pnl} /></strong></Card>
        <Card className="kpi"><span>Closed trades</span><strong>{count(data.n_trades)}</strong></Card>
        <Card className="kpi"><span>Hit rate</span><strong>{data.hit == null ? "—" : pct(data.hit)}</strong></Card>
      </BentoGrid>
      {data.last_decision && <Panel title="Latest decision" description={data.last_decision.date}><p>{data.last_decision.message}</p></Panel>}
      <EquityChart curve={data.equity_curve} />
      <OpenPositions positions={data.positions} />
      <TradeLog trades={data.trades} closed={data.n_trades} />
      <Panel title="Trading rule"><p>{data.rule}</p></Panel>
    </>}
  </>;
}
