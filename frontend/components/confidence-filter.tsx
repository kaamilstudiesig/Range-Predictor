"use client";

import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import type { Metrics } from "@/lib/api";

export const confidenceThreshold = (metrics?: Metrics) => metrics?.confidence?.threshold ?? .06;
export const isHighConfidence = (probability: number, threshold: number) => Math.abs(probability - .5) >= threshold - Number.EPSILON;

export function ConfidenceFilter({ high, onChange }: { high: boolean; onChange: (high: boolean) => void }) {
  return <ToggleGroup type="single" value={high ? "high" : "all"} variant="outline" aria-label="Call confidence"
    onValueChange={(value) => { if (value) onChange(value === "high"); }}>
    <ToggleGroupItem value="all" className="min-h-11">All calls</ToggleGroupItem>
    <ToggleGroupItem value="high" className="min-h-11">High-confidence</ToggleGroupItem>
  </ToggleGroup>;
}
