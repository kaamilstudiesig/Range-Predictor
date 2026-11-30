"use client";

import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { count, Empty, ErrorState, Loading, Panel, readable, useRequest } from "@/components/shared";
import { api, isStatic, type LiveJob } from "@/lib/api";

const controls = [
  ["morning", "Log morning predictions"],
  ["score", "Score predictions"],
  ["retrain", "Retrain live model"],
] as const;

export function LiveModels() {
  const live = useRequest(api.live);
  const versions = useRequest(api.versions);
  const [pending, setPending] = useState<LiveJob>();
  const [failure, setFailure] = useState<{ job: LiveJob; message: string }>();
  const [message, setMessage] = useState("");

  const run = async (job: LiveJob) => {
    setPending(job);
    setFailure(undefined);
    setMessage("");
    try {
      const result = await api.runLive(job);
      setMessage(result.message);
      toast.success(result.message);
    } catch (error) {
      setFailure({ job, message: error instanceof Error ? error.message : "Live job failed." });
    } finally {
      live.retry();
      versions.retry();
      setPending(undefined);
    }
  };

  return <Panel title="Live model versions"
    description={live.data && `${live.data.model_version} active · ${count(live.data.n_predictions)} logged · ${count(live.data.pending)} awaiting scores${isStatic ? "" : ` · New York schedule ${live.data.scheduler.enabled ? "on" : "off"}`}`}>
    <div className="controls">{controls.map(([job, label]) =>
      <Button key={job} variant="outline" disabled={isStatic || !!pending || !!live.data?.scheduler.busy || live.loading} onClick={() => void run(job)}>
        {pending === job ? "Running…" : label}
      </Button>
    )}</div>
    {isStatic && <p className="muted my-2 text-sm">Runs daily via GitHub Actions</p>}
    {message && <p role="status">{message}</p>}
    {failure && <ErrorState message={failure.message} retry={() => void run(failure.job)} />}
    {live.error && <ErrorState message={live.error} retry={live.retry} />}
    {versions.error ? <ErrorState message={versions.error} retry={versions.retry} /> : versions.loading
      ? <Loading label="Loading model versions" />
      : versions.data?.length ? <Table scrollLabel="Scrollable live model history">
        <TableHeader><TableRow><TableHead>Version</TableHead><TableHead>Trained through</TableHead><TableHead>Training rows</TableHead><TableHead>News labels</TableHead><TableHead>Pine</TableHead></TableRow></TableHeader>
        <TableBody>{[...versions.data].reverse().map((version) =>
          <TableRow key={version.version}>
            <TableHead scope="row">{version.version}{version.current && " · Active"}</TableHead>
            <TableCell>{version.trained_through ?? "—"}</TableCell>
            <TableCell>{version.n_rows == null ? "—" : count(version.n_rows)}</TableCell>
            <TableCell>{version.news_source === "none" ? "Placeholder" : version.news_source ? readable(version.news_source) : "—"}</TableCell>
            <TableCell>{version.has_pine ? "Ready" : "—"}</TableCell>
          </TableRow>
        )}</TableBody>
      </Table> : <Empty>No saved model versions.</Empty>}
  </Panel>;
}
