"use client";

import { useEffect, useRef, useState } from "react";
import { Meter } from "@/components/charts/Bars";
import { LineChart } from "@/components/charts/LineChart";
import { useConsole } from "@/components/console/ConsoleProvider";
import { api } from "@/lib/api";
import { column, extent, LABEL_HEX, LABEL_TEXT, pct, sensor } from "@/lib/format";
import type { PlaygroundResult, PlayMode } from "@/lib/types";

const MODES: { mode: PlayMode; name: string; tone: string }[] = [
  { mode: "drift", name: "Fault: drift", tone: "btn-fault" },
  { mode: "noise_spike", name: "Fault: noise spike", tone: "btn-fault" },
  { mode: "spoofing", name: "Attack: spoofing", tone: "btn-attack" },
  { mode: "injection", name: "Attack: high-frequency injection", tone: "btn-attack" },
];

type Param = "drift" | "noise" | "spoof_val" | "inject_freq" | "inject_amp";

const SLIDERS: Record<PlayMode, { param: Param; label: string; min: number; max: number; step: number; digits: number }[]> = {
  drift: [{ param: "drift", label: "Drift magnitude (ramp height)", min: 0, max: 8, step: 0.2, digits: 1 }],
  noise_spike: [{ param: "noise", label: "Noise spike standard deviation (σ)", min: 0.1, max: 10, step: 0.2, digits: 1 }],
  spoofing: [{ param: "spoof_val", label: "Spoofing override magnitude (σ)", min: 1, max: 25, step: 0.5, digits: 1 }],
  injection: [
    { param: "inject_freq", label: "Injection frequency", min: 1, max: 30, step: 1, digits: 0 },
    { param: "inject_amp", label: "Injection amplitude", min: 0.5, max: 6, step: 0.2, digits: 1 },
  ],
};

const DEFAULTS: Record<Param, number> = { drift: 3.5, noise: 3.5, spoof_val: 10, inject_freq: 15, inject_amp: 2.5 };

/** The request body for the chosen mode, as a string so it can key the effect. */
function requestKey(mode: PlayMode, v: Record<Param, number>) {
  if (mode === "drift") return JSON.stringify({ mode, magnitude: v.drift });
  if (mode === "noise_spike") return JSON.stringify({ mode, magnitude: v.noise });
  if (mode === "spoofing") return JSON.stringify({ mode, spoof_val: v.spoof_val });
  return JSON.stringify({ mode, inject_freq: v.inject_freq, inject_amp: v.inject_amp });
}

export function PlaygroundScreen() {
  const { online } = useConsole();
  const [mode, setMode] = useState<PlayMode>("drift");
  const [values, setValues] = useState(DEFAULTS);
  const [result, setResult] = useState<{ key: string; data: PlaygroundResult } | null>(null);
  const [failure, setFailure] = useState<{ key: string; message: string } | null>(null);
  const latest = useRef(0);

  const key = requestKey(mode, values);

  useEffect(() => {
    const sequence = ++latest.current;
    const id = setTimeout(async () => {
      try {
        const data = await api<PlaygroundResult>("/sim/playground", JSON.parse(key));
        if (sequence !== latest.current) return;
        setResult({ key, data });
        setFailure(null);
      } catch (e) {
        if (sequence === latest.current) setFailure({ key, message: (e as Error).message });
      }
    }, 200);
    return () => clearTimeout(id);
    // `online` retries the same settings once the API comes back.
  }, [key, online]);

  const data = result?.data ?? null;
  const error = failure?.key === key ? failure.message : null;
  const stale = result?.key !== key;
  const color = data ? LABEL_HEX[data.label] : undefined;
  const [lo, hi] = data ? extent(data.window.flat()) : [-1, 1];

  return (
    <>
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="panel" aria-labelledby="play-title">
          <h1 id="play-title" className="panel-title text-xl">
            Parameter playground
          </h1>
          <p className="hint mt-1">
            Tune one anomaly and see where a normal signal turns into a fault, or a fault turns into a cyber attack.
          </p>
          <div className="mt-4 flex flex-wrap gap-2" role="group" aria-label="Anomaly class">
            {MODES.map((m) => (
              <button key={m.mode} type="button" className={`btn ${m.tone}`} aria-pressed={mode === m.mode}
                onClick={() => setMode(m.mode)}>
                {m.name}
              </button>
            ))}
          </div>
          <div className="mt-5 space-y-4">
            {SLIDERS[mode].map((s) => (
              <label key={s.param} className="block">
                <span className="flex justify-between gap-2 text-sm">
                  <span>{s.label}</span>
                  <strong>{values[s.param].toFixed(s.digits)}</strong>
                </span>
                <input type="range" min={s.min} max={s.max} step={s.step} value={values[s.param]}
                  onChange={(e) => setValues((v) => ({ ...v, [s.param]: Number(e.target.value) }))} />
              </label>
            ))}
          </div>
        </section>

        <section className="panel" aria-labelledby="play-response">
          <h2 id="play-response" className="panel-title">
            Detector response
          </h2>
          {error && (
            <p role="alert" className="mt-3 rounded-lg border border-attack/60 bg-attack/10 px-3 py-2 text-sm">
              {error}
            </p>
          )}
          {!data ? (
            !error && <p className="hint mt-3">Scoring the window…</p>
          ) : (
            <div style={{ opacity: stale ? 0.6 : 1 }}>
              <div role="status" className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-3"
                style={{ borderColor: color, background: `${color}14` }}>
                <div className="font-display text-xl font-semibold" style={{ color }}>
                  {LABEL_TEXT[data.label]}
                </div>
                <div className="text-right">
                  <div className="font-display text-3xl font-semibold">{pct(data.confidence, 1)}</div>
                  <div className="hint">confidence</div>
                </div>
              </div>
              <p className="mt-3 text-sm font-semibold">{data.headline}</p>
              <p className="hint">{data.summary}</p>
              <ul className="mt-4 space-y-3">
                {(
                  [
                    ["Statistical score", data.scores.statistical, data.scores.statistical.toFixed(3)],
                    ["Safety rule score", data.scores.rule, data.scores.rule.toFixed(3)],
                    ["Sequence model: attack probability", data.scores.sequence_attack, pct(data.scores.sequence_attack, 1)],
                  ] as const
                ).map(([name, value, text]) => (
                  <li key={name}>
                    <div className="mb-1 flex justify-between text-sm">
                      <span>{name}</span>
                      <strong>{text}</strong>
                    </div>
                    <Meter label={name} value={value} />
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>

      {data && (
        <section className="panel" aria-labelledby="play-wave">
          <h2 id="play-wave" className="panel-title">
            Waveform
          </h2>
          <p className="hint">Raw sensor values of the tuned window. All six charts share one scale.</p>
          <div className="mt-3 grid gap-3 sm:grid-cols-2 xl:grid-cols-3" style={{ opacity: stale ? 0.6 : 1 }}>
            {data.channel_cols.map((name, i) => (
              <figure key={name} className="min-w-0 rounded-lg bg-sunk/70 p-2">
                <figcaption className="text-xs font-semibold">{name}</figcaption>
                <LineChart
                  label={`${name} raw samples`}
                  height={140}
                  series={[{ name, color: "#3aa0ff", values: column(data.window, i) }]}
                  yDomain={[lo, hi]}
                  yTicks={[lo, (lo + hi) / 2, hi].map((value) => ({ value, label: sensor(value) }))}
                  legend={false}
                />
              </figure>
            ))}
          </div>
        </section>
      )}
    </>
  );
}
