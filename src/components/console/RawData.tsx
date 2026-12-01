"use client";

import { useState } from "react";
import { type LogEntry, SESSION } from "./ConsoleProvider";

/** A collapsed block whose text is only built once it is opened. */
function Disclosure({ title, text }: { title: string; text: () => string }) {
  const [open, setOpen] = useState(false);
  return (
    <section className="panel min-w-0">
      <details onToggle={(e) => setOpen(e.currentTarget.open)}>
        <summary>{title}</summary>
        {open && <pre className="code mt-3">{text()}</pre>}
      </details>
    </section>
  );
}

/** The body the browser posted, rebuilt from the response. */
function requestText({ response }: LogEntry): string {
  const { affected, hidden, choice, window } = response;
  const channels = affected === null ? "auto" : affected.length === 1 ? `ch_${affected[0]}` : "all";
  const body = { choice: hidden ? "mystery" : choice, channels, session_id: SESSION };
  const rows = window.slice(0, 3).map((row) => `  ${JSON.stringify(row)}`);
  return [
    "POST /api/sim/request",
    "Content-Type: application/json",
    "",
    JSON.stringify(body, null, 2),
    "",
    "The server generated this window and passed it to the detector",
    "with the 256 samples that precede it:",
    "",
    ...rows,
    `  ... ${window.length - rows.length} more rows of ${window[0]?.length ?? 0} values`,
  ].join("\n");
}

export function RawData({ entry }: { entry: LogEntry }) {
  return (
    <div className="grid items-start gap-4 lg:grid-cols-2">
      <Disclosure title="Request sent" text={() => requestText(entry)} />
      <Disclosure title="Raw response JSON" text={() => JSON.stringify(entry.response.diagnosis, null, 2)} />
    </div>
  );
}
