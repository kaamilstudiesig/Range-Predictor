"use client";

import { createRef, useMemo, useRef } from "react";
import { AnimatedBeam } from "@/components/ui/animated-beam";
import styles from "./roadmap.module.css";

export function PipelineRow({ id, title, labels }: { id: string; title: string; labels: readonly string[] }) {
  const container = useRef<HTMLDivElement>(null);
  const nodes = useMemo(() => labels.map(() => createRef<HTMLLIElement>()), [labels]);

  return <div className={styles.pipeline}>
    <h3 id={id}>{title}</h3>
    <div ref={container} className={styles.flow}>
      {labels.slice(1).map((label, index) => <AnimatedBeam key={label}
        containerRef={container} fromRef={nodes[index]} toRef={nodes[index + 1]}
        pathColor="var(--baseline)" pathOpacity={0.7} duration={2.8} delay={index * 0.22} />)}
      <ol className={styles.nodes} aria-labelledby={id} role="list">
        {labels.map((label, index) => <li key={label} ref={nodes[index]}>{label}</li>)}
      </ol>
    </div>
  </div>;
}
