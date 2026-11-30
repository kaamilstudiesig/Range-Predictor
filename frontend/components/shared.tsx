"use client";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { toast } from "sonner";
import { useEffect, useState, useSyncExternalStore } from "react";
import { latestToday, subscribeToday, type Model, type Sentiment } from "@/lib/api";

export const pct = (value: number, digits = 1) => Number.isFinite(value) ? new Intl.NumberFormat("en-US", { style: "percent", minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value) : "—";
export const count = (value: number) => value.toLocaleString("en-US");
export const dollars = (value: number) => value.toLocaleString("en-US", { style: "currency", currency: "USD" });
export const readable = (value: string) => value.replaceAll("_", " ");
export const models: Record<Model, string> = { price: "Price only", price_news: "Price + news" };

const emptyToday = () => undefined;
export const useToday = () => useSyncExternalStore(subscribeToday, latestToday, emptyToday);

export function useRequest<T>(load: (() => Promise<T>) | null) {
  const [version, setVersion] = useState(0);
  const [result, setResult] = useState<{ load: typeof load; version: number; data?: T; error?: string }>();
  useEffect(() => {
    if (!load) return;
    let current = true;
    Promise.resolve().then(load).then(
      (data) => { if (current) setResult({ load, version, data }); },
      (error: unknown) => { if (current) setResult({ load, version, error: error instanceof Error ? error.message : "Request failed." }); },
    );
    return () => { current = false; };
  }, [load, version]);
  const current = result?.load === load && result.version === version ? result : undefined;
  return { data: current?.data, error: current?.error, loading: !!load && !current, retry: () => setVersion((value) => value + 1) };
}

export function ErrorState({ message, retry }: { message: string; retry: () => void }) {
  useEffect(() => { toast.error(message, { id: message }); }, [message]);
  return <Alert variant="destructive" className="notice"><AlertDescription>Couldn’t load data. {message}</AlertDescription><Button variant="outline" onClick={retry}>Retry</Button></Alert>;
}

export function Heading({ title, description, actions }: { title: string; description: string; actions?: React.ReactNode }) {
  return <div className="page-heading"><div><h1>{title}</h1><p>{description}</p></div>{actions}</div>;
}

export function Panel({ title, description, children }: { title: string; description?: string; children: React.ReactNode }) {
  return <Card className="panel"><div className="panel-heading"><h2>{title}</h2>{description && <p>{description}</p>}</div>{children}</Card>;
}

export function Loading({ label, className = "h-28 w-full" }: { label: string; className?: string }) {
  return <div role="status" aria-label={label} aria-busy="true"><Skeleton className={className} /></div>;
}

export function Empty({ children }: { children: React.ReactNode }) {
  return <p className="empty" role="status">{children}</p>;
}

export function Label({ category, sentiment }: { category: string | null; sentiment: Sentiment | null }) {
  const label = sentiment === 1 ? "Positive" : sentiment === -1 ? "Negative" : sentiment === 0 ? "Neutral" : "Unlabeled sentiment";
  return <span className="label"><Tooltip><TooltipTrigger asChild><span className={sentiment === 1 ? "positive" : sentiment === -1 ? "negative" : "muted"} aria-label={label} role="img" tabIndex={0}>
    <span className="sentiment-dot" /> {sentiment === 1 ? "▲" : sentiment === -1 ? "▼" : "·"}
  </span></TooltipTrigger><TooltipContent>{label}</TooltipContent></Tooltip><Badge variant="outline" className="chip">{category ? readable(category) : "Unlabeled"}</Badge></span>;
}

export function ModelSelect({ value, onChange, disabled }: { value: Model; onChange: (model: Model) => void; disabled?: boolean }) {
  return <Select value={value} onValueChange={(model) => onChange(model as Model)} disabled={disabled}>
    <SelectTrigger aria-label="Model" className="min-h-11"><SelectValue /></SelectTrigger>
    <SelectContent>{Object.entries(models).map(([key, label]) => <SelectItem key={key} value={key}>{label}</SelectItem>)}</SelectContent>
  </Select>;
}
