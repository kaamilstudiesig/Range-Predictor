"use client";

import { useSyncExternalStore } from "react";
import { NumberTicker } from "@/components/ui/number-ticker";

const preference = "(prefers-reduced-motion: reduce)";
function subscribe(callback: () => void) {
  const query = matchMedia(preference);
  query.addEventListener("change", callback);
  return () => query.removeEventListener("change", callback);
}

export function MetricNumber({ value, decimals = 0, suffix = "" }: { value: number; decimals?: number; suffix?: string }) {
  const reduced = useSyncExternalStore(subscribe, () => matchMedia(preference).matches, () => true);
  if (!Number.isFinite(value)) return "—";
  const formatted = value.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  return reduced ? <>{formatted}{suffix}</> : <>
    <span className="sr-only">{formatted}{suffix}</span>
    <span aria-hidden="true"><NumberTicker value={value} decimalPlaces={decimals} />{suffix}</span>
  </>;
}
