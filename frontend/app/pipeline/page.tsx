"use client";

import { useMemo, useRef, type RefObject } from "react";
import { AnimatedBeam } from "@/components/ui/animated-beam";
import { api, isStatic } from "@/lib/api";
import { ErrorState, Heading, Loading, models, Panel, useRequest } from "@/components/shared";

const stages = [
  { title: "News", detail: "Daily headlines" },
  { title: "Qwen teacher", detail: "Category & sentiment" },
  { title: "FinBERT student", detail: "Distilled labels" },
  { title: "Features", detail: "Price, macro & news" },
  { title: "XGBoost", detail: "Direction classifier" },
  { title: "Predictions", detail: "Probability of up" },
  { title: "Evaluation", detail: "Walk-forward scoring" },
  { title: "Retrain", detail: "Use revealed outcomes" },
];

const edges = [
  [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 4],
] as const;
type StageStatus = "Available" | "Unavailable" | "Not reported" | "Checking" | "Awaiting GPU run";

function Diagram({ status, modelVersion }: { status: StageStatus[]; modelVersion?: string }) {
  const container = useRef<HTMLDivElement>(null);
  const nodes = useMemo(() => stages.map((): RefObject<HTMLLIElement | null> => ({ current: null })), []);
  return <div className="pipeline-flow" ref={container}>
    {edges.map(([from, to]) => <AnimatedBeam key={from} containerRef={container}
      fromRef={nodes[from]} toRef={nodes[to]} pathColor="var(--baseline)" pathOpacity={0.7}
      duration={2.8} delay={from * 0.22} loop={from === 7} />)}
    <ol className="pipeline-nodes" aria-label="Pipeline stages in execution order">
      {stages.map(({ title, detail }, index) => <li key={title} ref={nodes[index]}>
        <strong>{title}</strong><span>{detail}</span>
        <span className="node-status" data-status={status[index]}><i aria-hidden="true" />
          {title === "Retrain" && modelVersion ? `${status[index]} · ${modelVersion}` : status[index]}
        </span>
      </li>)}
    </ol>
    <p className="pipeline-loop">Retrain → XGBoost</p>
  </div>;
}

export default function PipelinePage() {
  const health = useRequest(api.health);
  const metrics = useRequest(api.metrics);
  const live = useRequest(api.live);
  const status = health.data;
  const finbert = status?.news_model === "finbert_cat";
  const hasModels = !!status?.models.length;
  const availability = (available: boolean, loading: boolean): StageStatus => {
    if (loading) return "Checking";
    return available ? "Available" : "Unavailable";
  };
  const distillation = metrics.data && metrics.data.distill == null
    ? "Awaiting GPU run"
    : availability(metrics.data?.distill != null, metrics.loading);
  const marks: StageStatus[] = [
    availability(!!status?.data_through, health.loading),
    distillation,
    distillation,
    health.loading ? "Checking" : "Not reported",
    availability(hasModels, health.loading),
    availability(!!status?.ok && hasModels, health.loading),
    availability(Object.keys(metrics.data?.models ?? {}).length > 0, metrics.loading),
    availability(!!live.data?.model_version, live.loading),
  ];
  return <>
    <Heading title="Pipeline" description="How headlines and market data become evaluated stock-direction calls." />
    <Panel title="From headlines to predictions">
      <Diagram status={marks} modelVersion={live.data?.model_version} />
      {health.error ? <ErrorState message={health.error} retry={health.retry} /> : status ?
        <div className="pipeline-status">
          <span>{isStatic ? "Snapshot" : "Backend"} <strong>{status.ok ? isStatic ? "Available" : "Online" : "Unavailable"}</strong></span>
          <span>Data through <strong>{status.data_through || "Unavailable"}</strong></span>
          <span>News model <strong>{finbert ? "FinBERT loaded" : "Unavailable"}</strong></span>
          <span>Models <strong>{status.models.map((model) => models[model]).join(", ") || "Unavailable"}</strong></span>
        </div> : <Loading label="Checking pipeline health" />}
    </Panel>
    <Panel title="Why predict direction?">
      <p>An up or down call asks whether the next close will be higher than the reference close. That gives each prediction a clear outcome and makes it possible to compare the model against an always-up baseline. The probability describes confidence in direction. It says nothing about how large the move will be.</p>
    </Panel>
  </>;
}
