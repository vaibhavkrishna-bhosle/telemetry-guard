"use client";

import { cap, LABEL_HEX } from "@/lib/format";
import type { Diagnosis } from "@/lib/types";
import { useConsole } from "./ConsoleProvider";
import { DetectorCards } from "./DetectorCards";
import { Measurements } from "./Measurements";
import { RawData } from "./RawData";
import { RequestLog } from "./RequestLog";
import { XaiSection } from "./Xai";

function Justification({ d }: { d: Diagnosis }) {
  const { verdict, behaviour } = d;
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[3fr_2fr]">
      <section className="panel space-y-3" aria-labelledby="why">
        <h2 id="why" className="panel-title">Why: {verdict.headline}</h2>
        <p className="text-sm leading-relaxed">{verdict.summary}</p>
        {behaviour.findings.length > 0 && (
          <div>
            <h3 className="text-sm font-semibold">Behaviour evidence by channel</h3>
            <ul className="mt-1 space-y-2">
              {behaviour.findings.map((f) => (
                <li
                  key={`${f.channel}-${f.behaviour}`}
                  className="border-l-2 pl-3 text-sm leading-relaxed"
                  style={{ borderColor: LABEL_HEX[f.category] }}
                >
                  <strong style={{ color: LABEL_HEX[f.category] }}>{f.title}</strong> ({f.category}): {f.evidence}
                </li>
              ))}
            </ul>
          </div>
        )}
        <p className="text-sm leading-relaxed">
          <strong>Model cross-check:</strong> {verdict.model_note}
        </p>
        <p className="hint">Decided by {verdict.source}.</p>
      </section>
      <section className="panel" aria-labelledby="why-not">
        <h2 id="why-not" className="panel-title">Why not the other classes</h2>
        <dl className="mt-3 space-y-3">
          {Object.entries(verdict.why_not).map(([other, reason]) => (
            <div key={other}>
              <dt className="text-sm font-semibold">Not {cap(other).toLowerCase()}</dt>
              <dd className="hint">{reason}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}

/** Everything behind the latest verdict, then the log of all requests. */
export function Details() {
  const { last, log } = useConsole();
  return (
    <>
      {last && (
        <div key={last.n} className="space-y-4">
          <Justification d={last.response.diagnosis} />
          <XaiSection d={last.response.diagnosis} />
          <DetectorCards d={last.response.diagnosis} />
          <Measurements d={last.response.diagnosis} />
          <RawData entry={last} />
        </div>
      )}
      {log.length > 0 && <RequestLog />}
    </>
  );
}
