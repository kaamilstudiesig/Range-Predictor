import { handleSchedule } from "@vercel/schedules";

// Private scheduled function (Vercel Schedules, no public URL). Backup trigger for the GitHub Actions
// daily loop: GitHub's own cron can be delayed or skipped, but workflow_dispatch starts promptly.
const REPO = "kaamilstudiesig/Range-Predictor";
const WORKFLOW = "daily.yml";

export const POST = handleSchedule(async (meta) => {
  const token = process.env.GITHUB_DISPATCH_TOKEN;
  if (!token) throw new Error("GITHUB_DISPATCH_TOKEN is not set");
  const headers = {
    Authorization: `Bearer ${token}`,
    Accept: "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
  };
  // Skip if a run already started in the last 3 hours (GitHub's own slot fired) - keeps this idempotent.
  const since = new Date(Date.now() - 3 * 3600_000).toISOString();
  const runs = await fetch(
    `https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/runs?per_page=10&created=%3E%3D${since}`,
    { headers },
  ).then((r) => r.json());
  const active = (runs.workflow_runs ?? []).find(
    (r: { status: string; conclusion: string | null }) =>
      r.status !== "completed" || r.conclusion === "success",
  );
  if (active) {
    console.log(`skip ${meta.executionId}: run ${active.id} already ${active.status}/${active.conclusion}`);
    return;
  }
  const res = await fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`, {
    method: "POST",
    headers,
    body: JSON.stringify({ ref: "main" }),
  });
  if (!res.ok) throw new Error(`dispatch failed ${res.status}: ${await res.text()}`);
  console.log(`dispatched daily loop for ${meta.scheduledAt.toISOString()} (${meta.executionId})`);
});
