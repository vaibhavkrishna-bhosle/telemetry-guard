"use client";

import { Meter } from "@/components/charts/Bars";
import { cap, LABEL_HEX, pct } from "@/lib/format";
import { useConsole } from "./ConsoleProvider";

const HEADINGS = ["#", "Time", "Sent", "Actual", "Verdict", "Confidence", "Evidence", "Rules alone said", "Correct", "Latency (ms)"];

export function RequestLog() {
  const { log, clearLog } = useConsole();
  // Unrevealed mystery windows are left out of the score, which would give them away.
  const known = log.filter((e) => e.revealed);
  const correct = known.filter((e) => e.response.diagnosis.label === e.response.true_label).length;
  const hidden = log.length - known.length;
  const tiles: [string, string | number][] = [
    ["Requests sent", log.length],
    ["Correct verdicts", `${correct} / ${known.length}`],
    ["Attacks flagged", log.filter((e) => e.response.diagnosis.label === "attack").length],
    ["Faults flagged", log.filter((e) => e.response.diagnosis.label === "fault").length],
  ];

  return (
    <section className="panel space-y-3" aria-labelledby="request-log">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id="request-log" className="panel-title">Request log</h2>
        <button type="button" className="btn" onClick={clearLog}>Clear log</button>
      </div>
      <dl className="grid grid-cols-2 gap-3 md:grid-cols-4">
        {tiles.map(([name, value]) => (
          <div key={name} className="rounded-lg bg-sunk/70 px-3 py-2">
            <dt className="hint">{name}</dt>
            <dd className="font-display text-2xl font-semibold">{value}</dd>
          </div>
        ))}
      </dl>
      {hidden > 0 && <p className="hint">{hidden} unrevealed mystery request(s) are not counted as correct or wrong.</p>}
      <div className="table-wrap max-h-96 overflow-auto">
        <table className="table">
          <thead>
            <tr>{HEADINGS.map((h) => <th key={h}>{h}</th>)}</tr>
          </thead>
          <tbody>
            {log.map(({ n, time, revealed, response: r }) => {
              const d = r.diagnosis;
              const said = d.verdict.behaviour_label ?? d.behaviour.label;
              const ok = d.label === r.true_label;
              return (
                <tr key={n}>
                  <td>{n}</td>
                  <td>{time}</td>
                  <td>{r.hidden ? (revealed ? `Mystery: ${r.title}` : "Mystery") : r.title}</td>
                  <td>{revealed ? `${r.true_label} (${r.choice === "normal" ? "baseline" : r.choice})` : "hidden"}</td>
                  <td style={{ color: LABEL_HEX[d.label] }}>{cap(d.label)}</td>
                  <td>
                    <div className="flex items-center gap-2">
                      <div className="w-20"><Meter label="Confidence" value={d.confidence} color={LABEL_HEX[d.label]} /></div>
                      {pct(d.confidence, 1)}
                    </div>
                  </td>
                  <td>{d.verdict.source}</td>
                  <td>{cap(said)}</td>
                  <td style={{ color: revealed ? LABEL_HEX[ok ? "normal" : "attack"] : undefined }}>
                    {revealed ? (ok ? "Yes" : "No") : "hidden"}
                  </td>
                  <td>{r.latency_ms.toFixed(1)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
