"use client";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Progress } from "@/components/ui/progress";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { DateField } from "@/components/date-field";
import { MetricNumber } from "@/components/metric-number";
import { toast } from "sonner";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, isStatic, type ReplayConfig, type ReplayEvent, type ReplayState } from "@/lib/api";
import { AccuracyChart, ChartKey } from "@/components/charts";
import { count, Empty, ErrorState, Heading, Loading, ModelSelect, Panel, pct, useRequest } from "@/components/shared";

type Day = Extract<ReplayEvent, { type: "day" }>;
type Retrain = Extract<ReplayEvent, { type: "retrain" }>;
type Point = Pick<Day, "date" | "running_acc" | "baseline_acc" | "momentum_acc">;
const series = [
  { key: "running_acc", label: "Replay model", color: "var(--accent)" },
  { key: "baseline_acc", label: "Always up", color: "var(--baseline)", dashed: true },
  { key: "momentum_acc", label: "Yesterday repeats", color: "var(--series)", dashed: true },
];
const initial: ReplayConfig = { start: "2023-01-03", end: "2023-12-29", model: "price_news", retrain_every: 21, speed_ms: 250, tickers: null };

export default function ReplayPage() {
  const health = useRequest(api.health);
  const [config, setConfig] = useState(initial);
  const [status, setStatus] = useState<ReplayState>();
  const [points, setPoints] = useState<Point[]>([]);
  const [day, setDay] = useState<Day>();
  const [retraining, setRetraining] = useState<Retrain[]>([]);
  const [stage, setStage] = useState("Checking replay state…");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<{ message: string; action: "connect" | "start" | "stop" }>();
  const connection = useRef<{ attempt: number; run: string | null; close?: () => void; timer?: ReturnType<typeof setTimeout> }>({ attempt: 0, run: null });

  const disconnect = useCallback(() => {
    const live = connection.current;
    live.attempt++;
    live.close?.();
    live.close = undefined;
    clearTimeout(live.timer);
    return live.attempt;
  }, []);

  const connect = useCallback(async function connect(retrying = false) {
    const attempt = disconnect();
    const live = connection.current;
    if (!retrying) setError(undefined);
    try {
      const snapshot = await api.state();
      if (live.attempt !== attempt) return;
      if (snapshot.run_id !== live.run) {
        live.run = snapshot.run_id;
        setPoints([]);
        setDay(undefined);
        setRetraining([]);
      }
      setStatus(snapshot);
      const { date, running_acc, baseline_acc, momentum_acc } = snapshot;
      if (date) setPoints((previous) => {
        return previous.some((point) => point.date === date) ? previous : [...previous, { date, running_acc, baseline_acc, momentum_acc }];
      });
      setError(undefined);
      setStage(snapshot.running ? "Replay running" : snapshot.run_id ? "Replay inactive" : "Ready to replay");
      if (!snapshot.running) return;
      live.close = api.stream((event) => {
        if (live.attempt !== attempt) return;
        if (event.type === "day") {
          setDay(event);
          setPoints((previous) => [...previous.filter((point) => point.date !== event.date), event].sort((a, b) => a.date.localeCompare(b.date)));
          setStatus((previous) => previous && { ...previous, date: event.date, day_index: event.day_index, n_days: event.n_days,
            running_acc: event.running_acc, baseline_acc: event.baseline_acc, momentum_acc: event.momentum_acc });
        } else if (event.type === "retrain") {
          toast.success(isStatic ? `Simulated retrain · ${count(event.n_train)} prior calls` : `Retrained on ${count(event.n_train)} rows`, { id: `${live.run}-${event.date}` });
          setRetraining((previous) => [...previous.filter((item) => item.date !== event.date), event]);
          setStatus((previous) => previous && { ...previous, n_retrains: previous.n_retrains + 1 });
        } else {
          disconnect();
          const failure = "error" in event && typeof event.error === "string" ? event.error : undefined;
          const stopped = "stopped" in event && event.stopped === true;
          setStatus((previous) => previous && { ...previous, running: false,
            day_index: !failure && !stopped ? previous.n_days : previous.day_index,
            running_acc: event.running_acc, baseline_acc: event.baseline_acc, momentum_acc: event.momentum_acc });
          setStage(failure ? "Replay interrupted" : stopped ? "Replay stopped" : "Replay complete");
          if (failure) setError({ message: failure, action: "start" });
        }
      }, () => {
        if (live.attempt !== attempt) return;
        setStage("Reconnecting…");
        live.timer = setTimeout(() => void connect(true), 1000);
      });
    } catch (err) {
      if (live.attempt !== attempt) return;
      setError({ message: err instanceof Error ? err.message : "Replay state is unavailable.", action: "connect" });
      setStage("Connection interrupted");
      if (retrying) live.timer = setTimeout(() => void connect(true), 3000);
    }
  }, [disconnect]);

  useEffect(() => {
    void Promise.resolve().then(() => connect());
    return () => { disconnect(); };
  }, [connect, disconnect]);

  const control = async (action: "start" | "stop") => {
    setError(undefined);
    setPending(true);
    const attempt = disconnect();
    try {
      if (action === "start") await api.start(config);
      else if (!(await api.stop()).ok) throw new Error("Replay could not be stopped.");
      if (connection.current.attempt !== attempt) return;
      await connect();
      if (action === "stop") setStage((previous) => previous === "Replay inactive" ? "Replay stopped" : previous);
    } catch (err) {
      if (connection.current.attempt !== attempt) return;
      setError({ message: err instanceof Error ? err.message : "Replay command failed.", action });
    } finally {
      setPending(false);
    }
  };

  const progress = status?.n_days ? Math.min(1, status.day_index / status.n_days) : 0;
  const ready = !!status && !pending;
  const disabled = status?.running || pending;
  const loading = (!status && !error) || pending;
  const speedLabel = `Speed · ${config.speed_ms} ms/day`;
  return <>
    <Heading title="Replay" description={isStatic ? "Replay saved Price + news calls with simulated retraining checkpoints." : "Follow the walk-forward simulation one trading day at a time."} />
    <Panel title="Replay controls">
      <form className="controls replay-controls" onSubmit={(event) => { event.preventDefault(); void control("start"); }}>
        <DateField label="Start date" value={config.start} max={config.end || undefined} disabled={disabled} onChange={(start) => setConfig({ ...config, start })} />
        <DateField label="End date" value={config.end} min={config.start || undefined} disabled={disabled} onChange={(end) => setConfig({ ...config, end })} />
        <div className="control-field"><span>Model</span><ModelSelect value={config.model} disabled={isStatic || disabled} onChange={(model) => setConfig({ ...config, model })} /></div>
        <label>Retrain every N days<Input type="number" min={1} step={1} required value={Number.isNaN(config.retrain_every) ? "" : config.retrain_every} disabled={disabled} onChange={(event) => setConfig({ ...config, retrain_every: event.target.valueAsNumber })} /></label>
        <div className="control-field"><span>{speedLabel}</span><Slider aria-label="Replay speed" min={50} max={1500} step={50} value={[config.speed_ms]} disabled={isStatic ? pending : disabled} className="min-h-11 w-36"
          onValueChange={([speed_ms]) => { setConfig({ ...config, speed_ms }); if (isStatic) api.setReplaySpeed(speed_ms); }} /></div>
        <Button type="submit" disabled={!ready || status.running}>Start</Button>
        <Button variant="outline" type="button" onClick={() => void control("stop")} disabled={!ready || !status.running}>Stop</Button>
      </form>
      {error && <ErrorState message={error.message} retry={() => error.action === "connect" ? void connect() : void control(error.action)} />}
    </Panel>
    <Panel title="Running accuracy" description={config.model === "price_news" && health.data?.replay_has_news === false
      ? "Placeholder comparison. Replay news features are all zero." : undefined}>
      <div className="between"><div role="status">{stage}{status?.date && ` · ${status.date}`}</div><span className="muted">{status?.n_days ? `${count(status.day_index)} / ${count(status.n_days)} days` : "—"}</span></div>
      <Progress value={progress * 100} aria-label="Replay progress" className="my-3" />
      <div className="between"><ChartKey series={points.some((point) => point.momentum_acc !== undefined) ? series : series.slice(0, 2)} />{status?.date && <span className="muted"><MetricNumber value={status.running_acc * 100} decimals={2} suffix="%" /> vs {pct(status.baseline_acc, 2)}</span>}</div>
      {loading ? <Loading label="Loading replay accuracy" className="chart w-full" /> : <AccuracyChart data={points} series={isStatic ? series.slice(0, 2) : series} markers={retraining.map(({ date }) => date)} />}
    </Panel>
    <div className="split">
      <Panel title="Daily calls" description={day && `${day.date} · ${pct(day.day_acc)} correct · ✓ Correct / × Wrong`}>
        {loading ? <Loading label="Loading daily calls" /> : day?.preds.length ? <div className="heat">{day.preds.map((call) => <Tooltip key={call.ticker}><TooltipTrigger asChild><span tabIndex={0} className={call.correct ? "positive" : "negative"}>
          {call.ticker} {call.pred ? "▲" : "▼"} {call.correct ? "✓" : "×"}
        </span></TooltipTrigger><TooltipContent>{call.ticker} · P(up) {pct(call.p_up, 2)} · Actual {call.actual_up ? "up" : "down"}</TooltipContent></Tooltip>)}</div> : <Empty>Waiting for a replay day.</Empty>}
      </Panel>
      <Panel title="Retrain log" description={status?.n_retrains ? `${count(status.n_retrains)} retrains reported` : undefined}>
        {loading ? <Loading label="Loading retrain events" /> : retraining.length ? <ul className="news-list event-log">{[...retraining].reverse().map(({ date, n_train, train_acc_recent }) => <li key={date}>
          <time dateTime={date}>{date}</time>
          <div>{isStatic ? `Simulated retrain · ${count(n_train)} prior calls` : `Retrained on ${count(n_train)} rows`}</div>
          <p>{isStatic ? "Prior 60-day call accuracy" : "Recent training accuracy"} {isStatic && !n_train ? "—" : pct(train_acc_recent)}</p>
        </li>)}</ul> : <Empty>Retrain events will appear here as they arrive.</Empty>}
      </Panel>
    </div>
  </>;
}
