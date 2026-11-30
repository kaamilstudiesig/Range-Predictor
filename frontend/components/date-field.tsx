"use client";

import { CalendarDays } from "lucide-react";
import { useId, useState } from "react";
import { Button } from "@/components/ui/button";
import { Calendar } from "@/components/ui/calendar";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

const parseDate = (value: string) => value ? new Date(value + "T00:00:00") : undefined;
const dateString = (date: Date) => [
  date.getFullYear(), String(date.getMonth() + 1).padStart(2, "0"), String(date.getDate()).padStart(2, "0"),
].join("-");

export function DateField({ label, value, min, max, disabled, onChange }: {
  label: string; value: string; min?: string; max?: string; disabled?: boolean; onChange: (value: string) => void;
}) {
  const id = useId();
  const [open, setOpen] = useState(false);
  return <div className="control-field">
    <label htmlFor={id}>{label}</label>
    <div className="date-entry">
      <Input id={id} type="date" value={value} min={min} max={max} required disabled={disabled}
        onChange={(event) => onChange(event.target.value)} />
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger asChild>
          <Button type="button" variant="outline" size="icon" disabled={disabled} aria-label={`Choose ${label.toLowerCase()}`}>
            <CalendarDays />
          </Button>
        </PopoverTrigger>
        <PopoverContent aria-label={`Choose ${label.toLowerCase()}`} className="w-auto p-0" align="start">
          <Calendar mode="single" selected={parseDate(value)} defaultMonth={parseDate(value)}
            disabled={[...(min ? [{ before: parseDate(min)! }] : []), ...(max ? [{ after: parseDate(max)! }] : [])]}
            onSelect={(date) => { if (date) { onChange(dateString(date)); setOpen(false); } }} />
        </PopoverContent>
      </Popover>
    </div>
  </div>;
}
