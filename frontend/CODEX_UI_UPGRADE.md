# Codex pass 2 — swap hand-made UI for well-built components

Work ONLY in `frontend/`. Keep the current pages, data flow, API types, mock mode and design language (dark-first,
calm, one accent, green/red + ▲▼, tabular numbers). No git. Read `CODEX_BRIEF.md` design rules again — they still apply.

1. **shadcn/ui** (`npx shadcn@latest init -d` then `add`): replace hand-rolled primitives with Button, Card, Badge,
   Tabs (range/model toggles), ToggleGroup, Select, Slider (replay speed), Input/Calendar date pickers (replay range),
   Table (per-ticker accuracy, Today table — sortable headers), Tooltip, Skeleton (every loading state),
   Sheet (mobile nav), Separator, Progress (replay progress), Sonner (toasts: "Retrained on 15,230 rows", errors).
   Theme the shadcn tokens to our palette so it does not look stock.
2. **shadcn Charts** (`chart` component, Recharts-based) for all Recharts charts: ChartContainer + ChartTooltip +
   consistent series colours in CSS vars for both themes. Keep lightweight-charts for candlesticks.
3. **Magic UI** (`npx shadcn@latest add "https://magicui.design/r/<name>"`):
   - `animated-beam` on /pipeline: real nodes (News → Qwen teacher → FinBERT student → Features → XGBoost →
     Predictions → Evaluation, with a beam looping Evaluation → Retrain → XGBoost). Status dot per node from /api/health.
   - `number-ticker` for KPI values on Overview and the running accuracy on /replay (respect reduced motion).
   - `bento-grid` for the Overview KPI + verdict layout, quiet styling (no glow/gradients).
4. Empty, error and loading states: Skeletons while loading, an inline Alert with Retry on error, a friendly empty state
   ("Awaiting GPU run") where distill is null.
5. Accessibility: focus rings visible, all icon buttons have aria-labels, charts have an aria-label summary.
Done = `npm run build` + `npm run lint` clean, mock mode renders every page without console errors at 360px and 1440px.
Final report < 120 words, listing the components added.
