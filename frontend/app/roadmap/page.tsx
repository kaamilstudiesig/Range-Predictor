import type { Metadata } from "next";
import { Heading } from "@/components/shared";
import { Badge } from "@/components/ui/badge";
import { BentoGrid } from "@/components/ui/bento-grid";
import { Card } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { roadmap } from "@/lib/roadmap-content";
import { PipelineRow } from "./pipeline-row";
import styles from "./roadmap.module.css";

export const metadata: Metadata = {
  title: roadmap.title,
  description: roadmap.intro,
};

export default function RoadmapPage() {
  const { title, intro, built, findings, law, blockers, stages, architecture, guardrails } = roadmap;

  return <>
    <header className={styles.hero}>
      <Heading title={title} description={intro} />
    </header>

    <section className={styles.section} aria-labelledby="what-we-built">
      <h2 id="what-we-built">What we built</h2>
      <BentoGrid className={styles.bento}>
        {built.map(({ label, detail }) => <Card key={label} className={`panel ${styles.tile}`}>
          <h3>{label}</h3>
          <p>{detail}</p>
        </Card>)}
      </BentoGrid>
    </section>

    <section className={styles.section} aria-labelledby="what-we-measured">
      <h2 id="what-we-measured">What we measured</h2>
      <Card className="panel">
        <Table className={`${styles.table} ${styles.findings}`} aria-labelledby="what-we-measured">
          <TableHeader>
            <TableRow>
              <TableHead scope="col">Test</TableHead>
              <TableHead scope="col">Result</TableHead>
              <TableHead scope="col">Verdict</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {findings.map(({ test, result, verdict }) => <TableRow key={test}>
              <TableHead scope="row">{test}</TableHead>
              <TableCell>{result}</TableCell>
              <TableCell>
                <Badge variant="outline" className={styles.badge}
                  data-tone={verdict === "no edge" || verdict === "fail" ? "neutral" : "amber"}>
                  {verdict}
                </Badge>
              </TableCell>
            </TableRow>)}
          </TableBody>
        </Table>
      </Card>
    </section>

    <section className={styles.section} aria-labelledby="why-the-ceiling">
      <h2 id="why-the-ceiling">Why the ceiling</h2>
      <Card className="panel">
        <figure className={styles.law}>
          <p className={styles.formula}>{law.formula}</p>
          <figcaption>{law.source}</figcaption>
        </figure>
        <Table className={`${styles.table} ${styles.comparison}`} aria-labelledby="why-the-ceiling">
          <TableHeader>
            <TableRow>
              <TableHead scope="col">Who</TableHead>
              <TableHead scope="col">IC</TableHead>
              <TableHead scope="col">Breadth</TableHead>
              <TableHead scope="col">Sharpe</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {law.rows.map(({ who, ic, breadth, sharpe }) => <TableRow key={who}>
              <TableHead scope="row">{who}</TableHead>
              <TableCell>{ic}</TableCell>
              <TableCell>{breadth}</TableCell>
              <TableCell>{sharpe}</TableCell>
            </TableRow>)}
          </TableBody>
        </Table>
        <p className={styles.takeaway}>{law.takeaway}</p>
      </Card>
    </section>

    <section className={styles.section} aria-labelledby="blockers">
      <h2 id="blockers">Blockers</h2>
      <div className={styles.blockers}>
        {blockers.map(({ name, now, fix }) => <Card key={name} className={`panel ${styles.tile}`}>
          <h3>{name}</h3>
          <dl className={styles.blockerDetails}>
            <dt>Now</dt><dd>{now}</dd>
            <dt>Fix</dt><dd>{fix}</dd>
          </dl>
        </Card>)}
      </div>
    </section>

    <section className={styles.section} aria-labelledby="roadmap-stages">
      <h2 id="roadmap-stages">Roadmap</h2>
      <ol className={styles.timeline} role="list">
        {stages.map(({ stage, goal, steps, success }) => <li key={stage}>
          <Card className="panel">
            <h3 className={styles.stage}>{stage}</h3>
            <p className={styles.goal}>{goal}</p>
            <ul className={styles.list}>
              {steps.map((step) => <li key={step}>{step}</li>)}
            </ul>
            <dl className={styles.success}>
              <dt>Success criterion</dt><dd>{success}</dd>
            </dl>
          </Card>
        </li>)}
      </ol>
    </section>

    <section className={styles.section} aria-labelledby="architecture">
      <h2 id="architecture">Architecture</h2>
      <Card className="panel">
        <div className={styles.architecture}>
          <PipelineRow id="architecture-now" title="Now" labels={architecture.now} />
          <PipelineRow id="architecture-target" title="Target" labels={architecture.target} />
        </div>
      </Card>
    </section>

    <section className={styles.section} aria-labelledby="guardrails">
      <h2 id="guardrails">Guardrails</h2>
      <Card className="panel">
        <ul className={styles.list}>
          {guardrails.map((guardrail) => <li key={guardrail}>{guardrail}</li>)}
        </ul>
      </Card>
    </section>
  </>;
}
