"use client";

import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts";
import { count, Empty, pct, readable } from "./shared";

const axis = { fill: "var(--muted)", fontSize: 12 };
type Series = { key: string; label: string; color: string; dashed?: boolean };

export function AccuracyChart<T extends { date: string }>({ data, series, markers = [] }: { data: T[]; series: Series[]; markers?: string[] }) {
  if (!data.length) return <Empty>Accuracy will appear when predictions are available.</Empty>;
  return <ChartContainer className="chart w-full aspect-auto" role="group"
    aria-label={`Accuracy over time: ${series.map(({ label }) => label).join(", ")}`}
    config={Object.fromEntries(series.map(({ key, label, color }) => [key, { label, color }]))}>
      <LineChart data={data} margin={{ left: 0, right: 18, top: 14, bottom: 5 }}>
        <CartesianGrid vertical={false} stroke="var(--border)" />
        <XAxis dataKey="date" tick={axis} tickLine={false} minTickGap={38} tickFormatter={(date: string) => date.slice(2)} />
        <YAxis width={50} tick={axis} tickLine={false} axisLine={false} tickFormatter={(n) => pct(n, 0)}
          domain={[(min: number) => Math.max(0, Math.floor((min - .025) * 20) / 20), (max: number) => Math.min(1, Math.ceil((max + .025) * 20) / 20)]} />
        <ChartTooltip isAnimationActive={false} content={<ChartTooltipContent valueFormatter={(value) => typeof value === "number" ? pct(value, 2) : "—"} />} />
        {markers.map((date) => <ReferenceLine key={date} x={date} stroke="var(--accent)" strokeOpacity={.55} strokeDasharray="3 4" />)}
        {series.map(({ key, label, dashed }) => <Line key={key} type="linear" dataKey={key} name={label} stroke={`var(--color-${key})`}
          strokeWidth={1.7} strokeDasharray={dashed ? "5 5" : undefined} dot={data.length === 1} isAnimationActive={false} />)}
      </LineChart>
  </ChartContainer>;
}

export function ChartKey({ series }: { series: Series[] }) {
  return <div className="chart-key">{series.map(({ key, color, label, dashed }) => <span key={key}><i style={{ borderColor: color, borderTopStyle: dashed ? "dashed" : "solid" }} />{label}</span>)}</div>;
}

export function Distribution({ rows, kind }: { rows: { label: string; value: number; color: string }[]; kind: "gain" | "count" }) {
  if (!rows.length) return <Empty>No data available.</Empty>;
  const horizontal = kind === "gain";
  return <ChartContainer className="w-full aspect-auto" style={{ height: horizontal ? rows.length * 29 + 38 : 265 }}
    role="group" aria-label={horizontal ? "Feature importance by model gain" : "Headline counts by category"}
    config={{ value: { label: horizontal ? "Gain" : "Headlines", color: "var(--accent)" } }}>
      <BarChart layout={horizontal ? "vertical" : "horizontal"} data={rows} margin={{ top: 4, right: 12, bottom: 10, left: 0 }}>
        <CartesianGrid vertical={horizontal} horizontal={!horizontal} stroke="var(--border)" />
        <XAxis type={horizontal ? "number" : "category"} dataKey={horizontal ? undefined : "label"} tick={axis} tickLine={false} minTickGap={10} tickFormatter={horizontal ? undefined : readable} />
        <YAxis type={horizontal ? "category" : "number"} dataKey={horizontal ? "label" : undefined} width={horizontal ? 125 : 52} tick={axis} tickLine={false} axisLine={false} tickFormatter={horizontal ? readable : undefined} />
        <ChartTooltip isAnimationActive={false} cursor={{ fill: "var(--hover)" }} content={<ChartTooltipContent
          valueFormatter={(value) => typeof value === "number" ? (horizontal ? String(value) : count(value)) : "—"} />} />
        <Bar dataKey="value" maxBarSize={horizontal ? 14 : 35} isAnimationActive={false}>
          {rows.map(({ label, color }) => <Cell key={label} fill={color} />)}
        </Bar>
      </BarChart>
  </ChartContainer>;
}
