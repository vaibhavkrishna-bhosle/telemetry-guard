"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Meter, Ribbon } from "@/components/charts/Bars";
import { api } from "@/lib/api";
import { cap, LABEL_HEX, pct } from "@/lib/format";
import type { History, StreamRow } from "@/lib/types";

type Kind = "fault" | "attack";

interface Config {
  steps: number;
  fault_ratio: number;
  attack_ratio: number;
}

interface Burst {
  kind: Kind;
  left: number;
}

const SESSION = "web-stream";
// How long one click keeps rewriting upcoming windows.
const INJECT_SECONDS = 2;
// Fastest request rate; keeps the page well under the API's 600 requests a minute.
const MIN_TICK_SECONDS = 0.5;
const DETAIL: Record<Kind, string> = { fault: "sensor drift", attack: "spoofing" };

function Slider({
  label,
  value,
  min,
  max,
  step,
  show,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  show: string;
  onChange: (v: number) => void;
}) {
  return (
    <label className="block min-w-0">
      <span className="flex justify-between gap-2 text-sm">
        <span>{label}</span>
        <strong>{show}</strong>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

function StatTile({ label, value, color }: { label: string; value: string; color?: string }) {
  return (
    <div className="panel">
      <div className="hint">{label}</div>
      <div className="font-display text-2xl font-semibold" style={{ color }}>
        {value}
      </div>
    </div>
  );
}

export function StreamScreen() {
  const [config, setConfig] = useState<Config>({ steps: 2000, fault_ratio: 0.1, attack_ratio: 0.1 });
  const [speed, setSpeed] = useState(8);
  const [resets, setResets] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [starting, setStarting] = useState(false);
  const [rows, setRows] = useState<StreamRow[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [history, setHistory] = useState<number | null>(null);
  const [armed, setArmed] = useState<Burst | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Bumped by every start and reset, so answers to earlier requests are dropped.
  const generation = useRef(0);
  const position = useRef(0);
  const burst = useRef<Burst | null>(null);
  const inFlight = useRef(false);
  // The last request sent; the next start or prepare waits for it. Never rejects.
  const pending = useRef<Promise<void>>(Promise.resolve());
  const preparedKey = useRef<string | null>(null);

  const tickSeconds = Math.max(1 / speed, MIN_TICK_SECONDS);

  // Prepare the dataset (and clear the receiver's memory) after a config change or reset.
  // The key guard stops this from wiping a paused run when the page is shown again.
  const key = `${config.steps}/${config.fault_ratio}/${config.attack_ratio}/${resets}`;
  useEffect(() => {
    if (preparedKey.current === key) return;
    const gen = generation.current;
    const id = setTimeout(() => {
      pending.current = pending.current.then(async () => {
        if (gen !== generation.current) return;
        try {
          const res = await api<{ n_windows: number; history: History }>("/sim/stream/start", {
            ...config,
            session_id: SESSION,
          });
          if (gen !== generation.current) return;
          preparedKey.current = key;
          setTotal(res.n_windows);
          setHistory(res.history.samples);
        } catch (e) {
          if (gen === generation.current) setError((e as Error).message);
        }
      });
    }, 300);
    return () => clearTimeout(id);
  }, [key, config]);

  const reset = () => {
    generation.current += 1;
    position.current = 0;
    burst.current = null;
    setPlaying(false);
    setStarting(false);
    setRows([]);
    setTotal(null);
    setHistory(null);
    setArmed(null);
    setError(null);
  };

  const change = (patch: Partial<Config>) => {
    reset();
    setConfig((c) => ({ ...c, ...patch }));
  };

  const start = () => {
    const gen = ++generation.current;
    position.current = 0;
    setPlaying(false);
    setStarting(true);
    setRows([]);
    setError(null);
    pending.current = pending.current.then(async () => {
      if (gen !== generation.current) return;
      try {
        const res = await api<{ n_windows: number; history: History }>("/sim/stream/start", {
          ...config,
          session_id: SESSION,
        });
        if (gen !== generation.current) return;
        preparedKey.current = key;
        setTotal(res.n_windows);
        setHistory(res.history.samples);
        setPlaying(res.n_windows > 0);
      } catch (e) {
        if (gen === generation.current) setError((e as Error).message);
      } finally {
        if (gen === generation.current) setStarting(false);
      }
    });
  };

  const arm = (kind: Kind) => {
    const next = { kind, left: Math.max(8, Math.round(speed * INJECT_SECONDS)) };
    burst.current = next;
    setArmed(next);
  };

  const step = useCallback(() => {
    if (inFlight.current) return;
    inFlight.current = true;
    const gen = generation.current;
    const count = Math.min(32, Math.max(1, Math.round(speed * tickSeconds)));
    const active = burst.current;
    const injectCount = active ? Math.min(active.left, count) : 0;

    pending.current = (async () => {
      try {
        const res = await api<{ rows: StreamRow[]; n_windows: number; finished: boolean; history: History }>(
          "/sim/stream/step",
          {
            ...config,
            session_id: SESSION,
            position: position.current,
            count,
            inject: injectCount > 0 ? active!.kind : null,
            inject_count: injectCount,
          },
        );
        if (gen !== generation.current) return;
        position.current += res.rows.length;
        // A burst armed while this request was out starts with the next one.
        if (active && burst.current === active) {
          const left = active.left - res.rows.filter((r) => r.injected).length;
          burst.current = left > 0 ? { kind: active.kind, left } : null;
          setArmed(burst.current);
        }
        setRows((prev) => [...prev, ...res.rows]);
        setTotal(res.n_windows);
        setHistory(res.history.samples);
        if (res.finished) setPlaying(false);
      } catch (e) {
        if (gen !== generation.current) return;
        setError((e as Error).message);
        setPlaying(false);
      } finally {
        inFlight.current = false;
      }
    })();
  }, [config, speed, tickSeconds]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(step, tickSeconds * 1000);
    return () => clearInterval(id);
  }, [playing, step, tickSeconds]);

  const latest = rows.at(-1);
  const correct = rows.filter((r) => r.correct).length;
  const shown = total === null ? rows.length : Math.min(rows.length, total);
  const finished = !playing && total !== null && total > 0 && rows.length >= total;

  return (
    <>
      <section className="panel" aria-labelledby="stream-title">
        <h1 id="stream-title" className="panel-title text-xl">
          Live telemetry stream
        </h1>
        <p className="hint mt-1 max-w-3xl">
          Run a continuous simulated satellite stream. While it plays, Inject fault or Inject attack rewrites the next
          couple of seconds of windows so you can watch the detector react.
        </p>
        <div className="mt-4 grid gap-x-6 gap-y-3 sm:grid-cols-2 xl:grid-cols-4">
          <Slider label="Stream length (steps)" min={500} max={10000} step={500} value={config.steps}
            show={config.steps.toLocaleString("en-US")} onChange={(steps) => change({ steps })} />
          <Slider label="Background fault ratio" min={0} max={0.3} step={0.01} value={config.fault_ratio}
            show={config.fault_ratio.toFixed(2)} onChange={(fault_ratio) => change({ fault_ratio })} />
          <Slider label="Background attack ratio" min={0} max={0.3} step={0.01} value={config.attack_ratio}
            show={config.attack_ratio.toFixed(2)} onChange={(attack_ratio) => change({ attack_ratio })} />
          <Slider label="Speed (windows per second)" min={1} max={25} step={1} value={speed} show={String(speed)}
            onChange={setSpeed} />
        </div>
        <div className="mt-4 flex flex-wrap gap-2">
          <button type="button" className="btn btn-primary" onClick={start} disabled={starting || total === 0}>
            {starting ? "Starting…" : "Start streaming"}
          </button>
          <button type="button" className="btn" onClick={() => { reset(); setResets((n) => n + 1); }}>
            Reset stream
          </button>
          <button type="button" className="btn btn-fault sm:ml-auto" onClick={() => arm("fault")}>
            Inject fault
          </button>
          <button type="button" className="btn btn-attack" onClick={() => arm("attack")}>
            Inject attack
          </button>
        </div>
        {error && (
          <p role="alert" className="mt-3 rounded-lg border border-attack/60 bg-attack/10 px-3 py-2 text-sm">
            {error}
          </p>
        )}
        <div role="status">
          {armed && (
            <p className="mt-3 rounded-lg border px-3 py-2 text-sm"
              style={{ borderColor: LABEL_HEX[armed.kind], background: `${LABEL_HEX[armed.kind]}14` }}>
              {playing
                ? `Injecting ${armed.kind} (${DETAIL[armed.kind]}): ${armed.left} window(s) left in this burst.`
                : `${cap(armed.kind)} injection armed (${DETAIL[armed.kind]}) for ${armed.left} windows. Press Start streaming to run it.`}
            </p>
          )}
        </div>
      </section>

      {rows.length === 0 ? (
        <section className="panel">
          <p className="hint">
            {total === 0
              ? "This stream is too short for a single window."
              : total === null
                ? "Preparing the stream…"
                : `Ready: ${total} windows prepared. Press Start streaming to run the detector on them.`}
          </p>
        </section>
      ) : (
        <>
          <section className="panel" aria-label="Stream progress">
            <div className="mb-2 flex justify-between text-sm">
              <span>{playing ? "Streaming" : finished ? "Stream finished" : "Stream stopped"}</span>
              <strong>
                window {shown} of {total ?? "?"}
              </strong>
            </div>
            <Meter label="Stream progress" value={total ? shown / total : 0} />
          </section>

          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <StatTile label="Stream accuracy" value={pct(correct / rows.length, 1)} />
            <StatTile label="Latest prediction" value={latest ? cap(latest.predicted_label) : "-"}
              color={latest ? LABEL_HEX[latest.predicted_label] : undefined} />
            <StatTile label="Confidence" value={latest ? pct(latest.confidence, 1) : "-"} />
            <StatTile label="Receiver history (samples)" value={history === null ? "-" : history.toLocaleString("en-US")} />
          </div>

          <section className="panel" aria-labelledby="truth">
            <h2 id="truth" className="panel-title">
              Ground truth against prediction
            </h2>
            <p className="hint mb-3">
              One cell per window, left to right, from step {rows[0].t_start} to step {latest?.t_start}.
            </p>
            <Ribbon
              label="Ground truth and predicted class for every window"
              total={total ?? rows.length}
              tracks={[
                { name: "Truth", cells: rows.map((r) => r.true_label) },
                { name: "Predicted", cells: rows.map((r) => r.predicted_label) },
              ]}
            />
          </section>

          <section className="panel" aria-labelledby="latest-windows">
            <h2 id="latest-windows" className="panel-title mb-2">
              Latest 15 windows
            </h2>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    {["Start step", "Injected", "Truth", "Predicted", "Confidence", "Statistical", "Rules",
                      "LSTM normal", "LSTM fault", "LSTM attack", "Correct"].map((h) => (
                      <th key={h} scope="col">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.slice(-15).reverse().map((r) => (
                    <tr key={r.index}>
                      <td>{r.t_start}</td>
                      <td>{r.injected ?? "-"}</td>
                      <td style={{ color: LABEL_HEX[r.true_label] }}>{r.true_label}</td>
                      <td style={{ color: LABEL_HEX[r.predicted_label] }}>{r.predicted_label}</td>
                      <td>{r.confidence.toFixed(3)}</td>
                      <td>{r.statistical.toFixed(3)}</td>
                      <td>{r.rule.toFixed(3)}</td>
                      <td>{r.sequence.normal.toFixed(3)}</td>
                      <td>{r.sequence.fault.toFixed(3)}</td>
                      <td>{r.sequence.attack.toFixed(3)}</td>
                      <td className={r.correct ? undefined : "hit"}>{r.correct ? "yes" : "no"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </>
  );
}
