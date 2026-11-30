"use client";

import { Area, AreaChart, CartesianGrid, Line, LineChart, XAxis, YAxis } from "recharts";
import { Toggle } from "@/components/ui/toggle";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { ChartKey } from "@/components/charts";
import { Empty, Panel, pct } from "@/components/shared";
import type { EquityPoint } from "@/lib/api";

const series = [
  { key: "strategy", label: "Strategy", color: "var(--accent)" },
  { key: "spy", label: "SPY", color: "var(--baseline)", dashed: true },
];
const config = Object.fromEntries(series.map(({ key, label, color }) => [key, { label, color }]));
const axis = { fill: "var(--muted)", fontSize: 12 };
const margin = { left: 4, right: 18, top: 12, bottom: 5 };
const dateAxis = { dataKey: "date", tick: axis, tickLine: false, minTickGap: 38, tickFormatter: (date: string) => date.slice(2) };
const multiple = (value: number) => `${value.toFixed(2)}×`;

function drawdowns(points: EquityPoint[]) {
  const peak = { strategy: 0, spy: 0 };
  function drawdown(key: "strategy" | "spy", value: number | null) {
    if (value == null || !Number.isFinite(value)) return null;
    peak[key] = Math.max(peak[key], value);
    return peak[key] > 0 ? value / peak[key] - 1 : null;
  }
  return points.map(({ date, strategy, spy }) => ({ date, strategy: drawdown("strategy", strategy), spy: drawdown("spy", spy) }));
}

export function StrategyCharts({ equity, log, onLogChange }: { equity: EquityPoint[]; log: boolean; onLogChange: (log: boolean) => void }) {
  const points = [...equity].sort((a, b) => a.date.localeCompare(b.date));
  const drawdown = drawdowns(points);
  const positive = points.flatMap(({ strategy, spy }) => [strategy, spy]).filter((value): value is number => value != null && Number.isFinite(value) && value > 0);
  const hasEquity = points.some(({ strategy, spy }) => Number.isFinite(strategy) || Number.isFinite(spy));
  const hasDrawdown = drawdown.some(({ strategy, spy }) => strategy != null || spy != null);
  const logScale = log && positive.length > 0;
  const logDomain = logScale ? [Math.min(...positive) * .96, Math.max(...positive) * 1.04] : undefined;
  const chartPoints = logScale ? points.map(({ date, strategy, spy }) => ({
    date, strategy: strategy != null && strategy > 0 ? strategy : null, spy: spy != null && spy > 0 ? spy : null,
  })) : points;

  return <div className="split strategy-charts">
    <Panel title="Equity curve" description="Growth of an initial investment in the strategy and SPY.">
      {hasEquity ? <>
        <div className="between">
          <ChartKey series={series} />
          <Toggle pressed={logScale} onPressedChange={onLogChange} disabled={!positive.length} variant="outline">Log scale</Toggle>
        </div>
        <ChartContainer className="chart w-full aspect-auto" config={config} role="group" aria-label={`Strategy and SPY equity curves on a ${logScale ? "logarithmic" : "linear"} scale`}>
          <LineChart data={chartPoints} margin={margin}>
            <CartesianGrid vertical={false} stroke="var(--border)" />
            <XAxis {...dateAxis} />
            <YAxis width={65} tick={axis} tickLine={false} axisLine={false} tickFormatter={multiple}
              scale={logScale ? "log" : "linear"} domain={logDomain ?? ["auto", "auto"]} allowDataOverflow={logScale} />
            <ChartTooltip isAnimationActive={false} content={<ChartTooltipContent valueFormatter={(value) => typeof value === "number" ? multiple(value) : "—"} />} />
            {series.map(({ key, label, dashed }) => <Line key={key} dataKey={key} name={label} stroke={`var(--color-${key})`}
              strokeWidth={1.7} strokeDasharray={dashed ? "5 5" : undefined} dot={points.length === 1} isAnimationActive={false} />)}
          </LineChart>
        </ChartContainer>
      </> : <Empty>No equity data for this period.</Empty>}
    </Panel>
    <Panel title="Drawdown" description="Percentage below each series’ running equity peak.">
      {hasDrawdown ? <>
        <ChartKey series={series} />
        <ChartContainer className="chart w-full aspect-auto" config={config} role="group" aria-label="Strategy and SPY drawdown from running peaks">
          <AreaChart data={drawdown} margin={margin}>
            <CartesianGrid vertical={false} stroke="var(--border)" />
            <XAxis {...dateAxis} />
            <YAxis width={65} tick={axis} tickLine={false} axisLine={false} tickFormatter={(value: number) => pct(value, 0)} domain={["auto", 0]} />
            <ChartTooltip isAnimationActive={false} content={<ChartTooltipContent valueFormatter={(value) => typeof value === "number" ? pct(value, 2) : "—"} />} />
            {series.map(({ key, label, dashed }) => <Area key={key} dataKey={key} name={label} stroke={`var(--color-${key})`}
              fill={`var(--color-${key})`} fillOpacity={.15} strokeDasharray={dashed ? "5 5" : undefined} baseValue={0} isAnimationActive={false} />)}
          </AreaChart>
        </ChartContainer>
      </> : <Empty>No drawdown data for this period.</Empty>}
    </Panel>
  </div>;
}
