"use client";

import { Meter } from "@/components/charts/Bars";
import { LineChart } from "@/components/charts/LineChart";
import { Globe, type NodeStatus } from "@/components/Globe";
import { API_DOWN } from "@/lib/api";
import { cap, column, extent, LABEL_HEX, LABEL_TEXT, LABELS, pct, sensor } from "@/lib/format";
import type { Choice, SimResponse } from "@/lib/types";
import { useConsole } from "./ConsoleProvider";
import { tamperedText } from "./shared";

const GROUPS: { title: string; tone: string; buttons: [Choice, string][] }[] = [
  {
    title: "Equipment faults",
    tone: "btn-fault",
    buttons: [
      ["drift", "Sensor drift"],
      ["stuck_at", "Stuck-at"],
      ["dropout", "Dropout"],
      ["noise_spike", "Noise burst"],
    ],
  },
  {
    title: "Cyber attacks",
    tone: "btn-attack",
    buttons: [
      ["spoofing", "Spoofing"],
      ["replay", "Replay"],
      ["injection", "Injection"],
    ],
  },
  {
    title: "Other",
    tone: "",
    buttons: [
      ["normal", "Normal"],
      ["mystery", "Mystery"],
    ],
  },
];

/** Shown until the API says which channels the model uses. */
const CHANNELS = ["ch_0", "ch_1", "ch_2", "ch_3", "ch_4", "ch_5"];

/** Each channel's status in a verdict: the category of its behaviour finding. */
function statuses(response: SimResponse | undefined, names: string[]) {
  return names.map((name): { name: string; status: NodeStatus; note: string } => {
    if (!response) return { name, status: "idle", note: "waiting for telemetry" };
    const finding = response.diagnosis.behaviour.findings.find((f) => f.channel === name);
    return finding
      ? { name, status: finding.category, note: finding.title }
      : { name, status: "normal", note: "no abnormal behaviour found" };
  });
}

export function SpacecraftPanel() {
  const { meta, last, history, clearHistory, online, busy } = useConsole();
  const r = last?.response;
  const missing = r ? r.window.flat().filter((v) => v === null).length : 0;
  const flagged = r ? [...new Set(r.diagnosis.behaviour.findings.map((f) => f.channel))] : [];

  return (
    <section className="panel" aria-labelledby="spacecraft">
      <h2 id="spacecraft" className="panel-title">Simulated satellite</h2>
      <p className="hint">
        {meta ? `${meta.n_channels} sensor channels, judged one ${meta.window_size}-step window at a time.` : "Sensor channels, judged one window at a time."}
      </p>

      <h3 className="mt-4 text-sm font-semibold">Last window</h3>
      <div className="row">
        <span>Status</span>
        <span style={{ color: r ? LABEL_HEX[r.diagnosis.label] : undefined }}>{r ? cap(r.diagnosis.label) : "No request yet"}</span>
      </div>
      <div className="row"><span>Confidence</span><span>{r ? pct(r.diagnosis.confidence, 1) : "-"}</span></div>
      <div className="row"><span>Time steps</span><span>{r ? r.window.length : "-"}</span></div>
      <div className="row"><span>Peak deviation</span><span>{r ? `${r.diagnosis.rule_details.max_abs_val.toFixed(2)}σ` : "-"}</span></div>
      <div className="row"><span>Missing samples</span><span>{r ? missing : "-"}</span></div>
      <div className="row"><span>Channels flagged</span><span>{r ? flagged.join(", ") || "none" : "-"}</span></div>
      <div className="row"><span>Channels tampered</span><span>{last ? tamperedText(last) : "-"}</span></div>

      <h3 className="mt-4 text-sm font-semibold">Detector in use</h3>
      <div className="row"><span>Model version</span><span>{meta?.model_version ?? "-"}</span></div>
      <div className="row"><span>Channels</span><span>{meta ? meta.channel_cols.join(", ") : "-"}</span></div>
      <div className="row"><span>Window / stride</span><span>{meta ? `${meta.window_size} / ${meta.stride} steps` : "-"}</span></div>
      <div className="row"><span>Sequence model</span><span>{meta ? `LSTM, ${meta.sequence_backend ?? "torch"}` : "-"}</span></div>
      <div className="row"><span>Fusion</span><span>calibrated boosting</span></div>

      <h3 className="mt-4 text-sm font-semibold">Receiver memory</h3>
      <div className="row">
        <span>Samples kept</span>
        <span>
          {history === null || !meta
            ? "-"
            : `${history.toLocaleString("en-US")} / ${meta.history_capacity.toLocaleString("en-US")}`}
        </span>
      </div>
      <p className="hint mt-2">Used for the context baseline and to search for replayed data.</p>
      <button type="button" className="btn mt-3 w-full" onClick={clearHistory} disabled={online !== true || busy}>
        Clear replay buffer
      </button>
    </section>
  );
}

function VerdictStrip() {
  const { last, busy, reveal } = useConsole();
  if (!last) {
    return (
      <p className="hint rounded-xl border border-dashed border-edge px-4 py-3 text-center" role="status">
        {busy ? "Sending telemetry…" : "Choose a behaviour above to send your first telemetry window."}
      </p>
    );
  }
  const r = last.response;
  const color = LABEL_HEX[r.diagnosis.label];
  const correct = r.diagnosis.label === r.true_label;
  return (
    <div
      role="status"
      className="flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-3"
      style={{ borderColor: color, background: `${color}14`, opacity: busy ? 0.6 : 1 }}
    >
      <div className="min-w-0">
        <div className="font-display text-xl font-semibold" style={{ color }}>{LABEL_TEXT[r.diagnosis.label]}</div>
        <div className="hint">
          Request #{last.n}:{" "}
          {last.revealed ? (
            <>
              sent {r.title.toLowerCase()} ({r.true_label}){r.hidden ? " as a mystery window" : ""}.{" "}
              <strong style={{ color: correct ? LABEL_HEX.normal : LABEL_HEX.fault }}>
                {correct ? "Verdict is correct." : "Verdict does not match."}
              </strong>
            </>
          ) : (
            <>
              mystery window.{" "}
              <button type="button" className="cursor-pointer font-semibold text-beam underline" onClick={reveal}>
                Reveal what was sent
              </button>
            </>
          )}
        </div>
        <div className="hint">
          Decided by {r.diagnosis.verdict.source}. Scored in {r.latency_ms.toFixed(0)} ms.
        </div>
      </div>
      <div className="text-right">
        <div className="font-display text-3xl font-semibold">{pct(r.diagnosis.confidence, 1)}</div>
        <div className="hint">confidence</div>
      </div>
    </div>
  );
}

export function LinkPanel() {
  const { meta, channel, setChannel, send, busy, last, error, online } = useConsole();
  const names = meta?.channel_cols ?? CHANNELS;
  return (
    <section className="panel flex flex-col gap-3" aria-labelledby="link">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id="link" className="panel-title">Send telemetry and watch the verdict</h2>
        <label className="hint flex items-center gap-2">
          Target sensor
          <select className="field" value={channel} onChange={(e) => setChannel(e.target.value)}>
            <option value="auto">Random subset (realistic)</option>
            {names.map((n) => (
              <option key={n} value={n}>Channel {n}</option>
            ))}
            <option value="all">All channels</option>
          </select>
        </label>
      </div>

      <div className="flex flex-wrap gap-x-4 gap-y-3">
        {GROUPS.map((g) => (
          <fieldset key={g.title} disabled={busy || online === false}>
            <legend className="hint mb-1">{g.title}</legend>
            <div className="flex flex-wrap gap-1.5">
              {g.buttons.map(([choice, text]) => (
                <button
                  key={choice}
                  type="button"
                  className={`btn ${g.tone}`}
                  onClick={() => send(choice)}
                  title={choice === "mystery" ? "Send a random behaviour without revealing it" : undefined}
                >
                  {text}
                </button>
              ))}
            </div>
          </fieldset>
        ))}
      </div>

      {(error || online === false) && (
        <p role="alert" className="rounded-lg border border-attack/60 bg-attack/10 px-3 py-2 text-sm">
          {error ?? API_DOWN}
        </p>
      )}
      <VerdictStrip />
      {last?.revealed && last.response.notes.map((n) => <p key={n} className="hint">{n}</p>)}

      <Globe channels={statuses(last?.response, names)} />
      <p className="hint text-center">
        Each orbiting marker is a sensor channel, coloured by the last verdict. The Earth and orbits are illustrative.
      </p>
    </section>
  );
}

export function DetectorPanel() {
  const { last } = useConsole();
  const d = last?.response.diagnosis;
  const rows: { name: string; value: number | null; text: string }[] = [
    { name: "Statistical deviation", value: d?.component_scores.statistical ?? null, text: "score" },
    { name: "Safety rules", value: d?.component_scores.rule ?? null, text: "score" },
    { name: "LSTM sequence model", value: d?.sequence_details.anomaly_prob ?? null, text: "chance of anomaly" },
    { name: "Fusion classifier", value: d?.confidence ?? null, text: d ? `confidence in ${d.label}` : "confidence" },
  ];
  return (
    <section className="panel" aria-labelledby="detectors">
      <h2 id="detectors" className="panel-title">Live detectors</h2>
      <ul className="mt-3 space-y-3">
        {rows.map((row) => (
          <li key={row.name}>
            <div className="flex justify-between text-sm">
              <span>{row.name}</span>
              <strong>{row.value === null ? "-" : pct(row.value)}</strong>
            </div>
            <div className="hint mb-1">{row.text}</div>
            <Meter label={row.name} value={row.value ?? 0} />
          </li>
        ))}
      </ul>
    </section>
  );
}

export function AlertsPanel() {
  const { log } = useConsole();
  const alerts = log.filter((e) => e.response.diagnosis.label !== "normal").slice(0, 4);
  return (
    <section className="panel" aria-labelledby="alerts">
      <h2 id="alerts" className="panel-title">Alerts</h2>
      {alerts.length === 0 ? (
        <p className="hint mt-2">No faults or attacks flagged yet.</p>
      ) : (
        <ul className="mt-2 space-y-2">
          {alerts.map((e) => {
            const d = e.response.diagnosis;
            return (
              <li key={e.n} className="rounded-lg border-l-2 bg-white/4 px-3 py-2" style={{ borderColor: LABEL_HEX[d.label] }}>
                <div className="flex justify-between gap-2 text-sm font-semibold">
                  <span style={{ color: LABEL_HEX[d.label] }}>
                    {cap(d.label)}: {d.behaviour.findings.find((f) => f.category === d.label)?.title ?? "model verdict"}
                  </span>
                  <span className="hint">{e.time}</span>
                </div>
                <div className="hint">
                  {[...new Set(d.behaviour.findings.map((f) => f.channel))].join(", ") || "no single channel"},{" "}
                  {pct(d.confidence)} confidence
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

export function SignalsPanel() {
  const { last, meta } = useConsole();
  const names = meta?.channel_cols ?? CHANNELS;
  const states = statuses(last?.response, names);
  return (
    <section className="panel" aria-labelledby="signals">
      <h2 id="signals" className="panel-title">Telemetry that was sent</h2>
      {!last ? (
        <p className="hint mt-2">The sensor traces of your next window appear here.</p>
      ) : (
        <>
          <p className="hint">
            Raw sensor values over {last.response.window.length} time steps. Amber ticks mark missing samples.
          </p>
          <div className="mt-3 grid gap-3 sm:grid-cols-2 2xl:grid-cols-3">
            {names.map((name, i) => {
              const values = column(last.response.window, i);
              const { status, note } = states[i];
              const flagged = status === "fault" || status === "attack";
              const color = flagged ? LABEL_HEX[status] : "#3aa0ff";
              const [lo, hi] = extent(values, 0.12);
              const missing = values.flatMap((v, x) => (v === null ? [x] : []));
              return (
                <figure key={name} className="min-w-0 rounded-lg bg-sunk/70 p-2">
                  <figcaption className="flex justify-between gap-2 text-xs">
                    <strong>{name}</strong>
                    <span style={{ color }}>{flagged ? note : ""}</span>
                  </figcaption>
                  <LineChart
                    label={`${name} raw samples`}
                    height={96}
                    series={[{ name, color, values }]}
                    xDomain={[0, Math.max(values.length - 1, 1)]}
                    yDomain={[lo, hi]}
                    yTicks={[lo, hi].map((value) => ({ value, label: sensor(value) }))}
                    ticks={missing.map((x) => ({ x, y: (lo + hi) / 2, color: LABEL_HEX.fault }))}
                    legend={false}
                  />
                </figure>
              );
            })}
          </div>
        </>
      )}
    </section>
  );
}

export function HistoryPanel() {
  const { log } = useConsole();
  const recent = log.slice(0, 24).reverse();
  return (
    <section className="panel flex flex-col" aria-labelledby="confidence">
      <h2 id="confidence" className="panel-title">Verdict confidence</h2>
      <p className="hint">One bar per request, coloured by verdict.</p>
      <div className="mt-3 flex h-32 items-end gap-1 border-b border-edge/70">
        {recent.map((e) => {
          const d = e.response.diagnosis;
          return (
            <span
              key={e.n}
              title={`#${e.n}: ${d.label}, ${pct(d.confidence, 1)}`}
              className="max-w-5 flex-1 rounded-t"
              style={{ height: `${d.confidence * 100}%`, background: LABEL_HEX[d.label] }}
            />
          );
        })}
      </div>
      <div className="mt-2 flex flex-wrap gap-4">
        {LABELS.map((l) => (
          <span key={l} className="chip" style={{ color: LABEL_HEX[l] }}>
            <span className="text-mist">{l} {log.filter((e) => e.response.diagnosis.label === l).length}</span>
          </span>
        ))}
      </div>
    </section>
  );
}

export function EventsPanel() {
  const { log } = useConsole();
  return (
    <section className="panel" aria-labelledby="events">
      <h2 id="events" className="panel-title">Mission events</h2>
      {log.length === 0 ? (
        <p className="hint mt-2">Requests you send are listed here.</p>
      ) : (
        <ol className="mt-2">
          {log.slice(0, 7).map((e) => (
            <li key={e.n} className="row">
              <span>{e.time} {e.revealed ? e.response.title : "Mystery"}</span>
              <span style={{ color: LABEL_HEX[e.response.diagnosis.label] }}>{cap(e.response.diagnosis.label)}</span>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
