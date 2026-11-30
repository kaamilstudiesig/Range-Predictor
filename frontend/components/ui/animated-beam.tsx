"use client";

import { useEffect, useState, type RefObject } from "react";

interface AnimatedBeamProps {
  containerRef: RefObject<HTMLElement | null>;
  fromRef: RefObject<HTMLElement | null>;
  toRef: RefObject<HTMLElement | null>;
  pathColor: string;
  pathOpacity: number;
  duration: number;
  delay: number;
  loop?: boolean;
}

export function AnimatedBeam({ containerRef, fromRef, toRef, pathColor, pathOpacity, duration, delay, loop }: AnimatedBeamProps) {
  const [path, setPath] = useState("");
  useEffect(() => {
    const container = containerRef.current;
    const from = fromRef.current;
    const to = toRef.current;
    if (!container || !from || !to) return;

    const updatePath = () => {
      const bounds = container.getBoundingClientRect();
      const a = from.getBoundingClientRect();
      const b = to.getBoundingClientRect();
      const x1 = a.left - bounds.left + a.width / 2;
      const x2 = b.left - bounds.left + b.width / 2;
      const y1 = a.top - bounds.top + a.height / 2;
      const y2 = b.top - bounds.top + b.height / 2;
      if (loop && Math.abs(x1 - x2) < 1) {
        const right = bounds.width - 8;
        setPath(`M ${x1},${y1} H ${right} V ${y2} H ${x2}`);
      } else if (loop) {
        const bottom = bounds.height - 21;
        setPath(`M ${x1},${y1} V ${bottom} H ${x2} V ${y2}`);
      } else {
        setPath(`M ${x1},${y1} L ${x2},${y2}`);
      }
    };
    const observer = new ResizeObserver(updatePath);
    [container, from, to].forEach((element) => observer.observe(element));
    return () => observer.disconnect();
  }, [containerRef, fromRef, toRef, loop]);

  return <svg aria-hidden="true" className="pointer-events-none absolute inset-0 size-full" fill="none">
    <path d={path} stroke={pathColor} strokeOpacity={pathOpacity} strokeDasharray={loop ? "4 4" : undefined} />
    {path && <circle className="beam-pulse" r="2.5" fill="var(--accent)">
      <animateMotion path={path} begin={`${delay}s`} dur={`${duration}s`} repeatCount="indefinite" />
    </circle>}
  </svg>;
}
