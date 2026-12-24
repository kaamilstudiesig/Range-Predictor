"use client";

import Link from "next/link";
import { useState } from "react";
import { count, dollars, Empty, ErrorState, Heading, Loading, Panel, pct, useRequest } from "@/components/shared";
import { BentoGrid } from "@/components/ui/bento-grid";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { api, type RangeCall } from "@/lib/api";

const columns = [
  { key: "ticker", label: "Ticker" },
  { key: "p_wide", label: "P(wider than usual)" },
  { key: "expected_pct", label: "Expected range" },
  { key: "usual_pct", label: "Usual range" },
  { key: "close", label: "Last close" },
] as const;

export default function RangePage() {
  const { data, loading, error, retry } = useRequest(api.range);
  const [sort, setSort] = useState<{ key: keyof RangeCall; descending: boolean }>({ key: "p_wide", descending: true });
  const rows = [...(data?.calls ?? [])].sort((a, b) => {
    const left = a[sort.key], right = b[sort.key];
    const comparison = typeof left === "string" ? left.localeCompare(String(right)) : Number(left) - Number(right);
    return sort.descending ? -comparison : comparison;
  });
  const unseen = data?.test?.unseen;
  return <>
    <Heading title="Range forecast" description="How much each stock is likely to move in the next session. It does not say which way." />
    {error && <ErrorState message={error} retry={retry} />}
    {loading && <Loading label="Loading range forecast" className="h-48 w-full" />}
    {data && <>
      <BentoGrid className="kpis" aria-label="Range forecast accuracy">
        {unseen && <>
          <Card className="kpi"><span>Accuracy, 2024 onwards</span><strong>{pct(unseen.accuracy)}</strong><span>{count(unseen.n)} calls the model was not trained on</span></Card>
          <Card className="kpi"><span>Same answer every time</span><strong>{pct(unseen.always_same_answer)}</strong><span>Repeating today&apos;s result: {pct(unseen.repeat_today)}</span></Card>
          <Card className="kpi"><span>When at least 70% sure</span><strong>{pct(unseen.sure_accuracy)}</strong><span>{pct(unseen.sure_share)} of calls</span></Card>
        </>}
        <Card className="kpi"><span>Live accuracy</span><strong>{data.live.accuracy == null ? "—" : pct(data.live.accuracy)}</strong>
          <span>{data.live.n ? `${count(data.live.n)} calls over ${count(data.live.days)} days` : "Starts after the first scored session"}</span></Card>
      </BentoGrid>
      <Panel title="Next session" description={`Based on prices through ${data.asof}. Range is the day's high to low; usual is the median of the last 20 sessions.`}>
        {rows.length ? <Table scrollLabel="Scrollable range forecasts">
          <TableHeader><TableRow>{columns.map(({ key, label }) => <TableHead key={key} scope="col"
            aria-sort={sort.key === key ? sort.descending ? "descending" : "ascending" : undefined}>
            <Button variant="ghost" onClick={() => setSort({ key, descending: sort.key === key ? !sort.descending : key !== "ticker" })}>
              {label}{sort.key === key && <span aria-hidden="true">{sort.descending ? "↓" : "↑"}</span>}
            </Button>
          </TableHead>)}</TableRow></TableHeader>
          <TableBody>{rows.map((row) => <TableRow key={row.ticker}>
            <TableHead scope="row"><Link href={`/ticker/${encodeURIComponent(row.ticker)}`}>{row.ticker}</Link></TableHead>
            <TableCell className="probability">{pct(row.p_wide)}<Progress value={row.p_wide * 100} aria-label={`${row.ticker} probability of a wider range than usual`} className="h-1.5" /></TableCell>
            <TableCell>{pct(row.expected_pct, 2)}</TableCell>
            <TableCell>{pct(row.usual_pct, 2)}</TableCell>
            <TableCell>{dollars(row.close)}</TableCell>
          </TableRow>)}</TableBody>
        </Table> : <Empty>No range forecasts yet.</Empty>}
      </Panel>
    </>}
  </>;
}
