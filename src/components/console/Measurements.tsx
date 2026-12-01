import type { ChannelMeasure, Diagnosis } from "@/lib/types";
import { num } from "./shared";

const MEASURES = [
  "median_abs_z", "max_abs_z", "jitter", "repeat_frac", "missing_frac",
  "net_change", "trend_r2", "hf_std", "hf_concentration", "hf_peak_cycles", "replay_frac",
] satisfies (keyof ChannelMeasure)[];

/** One row per channel, one column per named value. */
function ChannelTable({ columns, rows }: { columns: string[]; rows: { channel: string; values: string[] }[] }) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Channel</th>
            {columns.map((c) => <th key={c}>{c}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.channel}>
              <td>{r.channel}</td>
              {r.values.map((v, i) => <td key={columns[i]}>{v}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const cell = (v: number | null) => num(v, v !== null && Number.isInteger(v) ? 0 : 3);

export function Measurements({ d }: { d: Diagnosis }) {
  const channels = d.behaviour.channels;
  const thresholds = Object.keys(channels[0]?.thresholds ?? {});
  return (
    <section className="panel">
      <details>
        <summary>Per-channel behaviour measurements</summary>
        <div className="mt-3 space-y-3">
          <ChannelTable
            columns={MEASURES}
            rows={channels.map((c) => ({ channel: c.channel, values: MEASURES.map((m) => cell(c[m])) }))}
          />
          <h3 className="text-sm font-semibold">Thresholds applied (calibrated per channel on normal training data)</h3>
          <ChannelTable
            columns={thresholds}
            rows={channels.map((c) => ({ channel: c.channel, values: thresholds.map((t) => cell(c.thresholds[t])) }))}
          />
          <p className="hint max-w-4xl">
            Values are relative to the window&apos;s context baseline. Spoofing: median level at or above spoof_level (or
            at or above spoof_smooth_level with jitter below natural_jitter). Stuck-at: 80% or more repeated values.
            Dropout: 20% or more missing or zeroed. Noise or injection: high-frequency std at or above hf_std (injection
            when 55% or more of that power is in one peak). Drift: ramp at or above drift_net with R² of 0.8 or more.
            Replay: share of 8-sample chunks that exactly copy earlier telemetry.
          </p>
        </div>
      </details>
    </section>
  );
}
