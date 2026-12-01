"use client";

import { LABEL_HEX, pct } from "@/lib/format";
import type { ChannelMeasure, Frame, Tile, Timelapse } from "@/lib/types";
import { DetectorChart, EvidenceChart, StreamChart, VerdictRibbon, WindowChart } from "./charts";

function VerdictCard({ frame, index, total, playing }: { frame: Frame; index: number; total: number; playing: boolean }) {
  const color = LABEL_HEX[frame.verdict];
  const matches = frame.verdict === frame.true_label;
  const rules = [
    frame.range_rule && "range",
    frame.jump_rule && "jump",
    frame.replay_rule && "replay",
  ].filter(Boolean);
  return (
    <section className="panel" style={{ borderColor: color }} aria-label="Verdict for this window">
      <p className="hint">
        {playing ? "Playing" : "Paused"}, window {index + 1} of {total}, steps {frame.t_start} to {frame.t_end}.{" "}
        <strong style={{ color: matches ? LABEL_HEX.normal : LABEL_HEX.fault }}>
          {matches ? "Matches" : "Differs from"} ground truth ({frame.true_label}).
        </strong>
      </p>
      <h2 className="mt-1 text-xl font-semibold" style={{ color }}>
        {frame.headline}, {pct(frame.confidence)} confidence
      </h2>
      <p className="mt-1 min-h-10 text-sm text-ice/90">{frame.summary}</p>
      <p className="hint mt-1">
        Evidence: {frame.source}. Fusion model said {frame.model_label}. Rules fired: {rules.join(", ") || "none"}.
      </p>
    </section>
  );
}

function MeasurementTile({ tile }: { tile: Tile }) {
  const color = tile.met ? LABEL_HEX[tile.kind] : "#6b83a8";
  const status = tile.met === true ? "condition met" : tile.met === false ? "not met" : "for context";
  return (
    <li className="rounded-lg border border-t-4 border-edge/60 bg-sunk/80 px-3 py-2" style={{ borderTopColor: color }}>
      <div className="text-xs text-mist">{tile.label}</div>
      <div className="font-display text-xl font-semibold whitespace-nowrap">{tile.value}</div>
      <div className="text-xs text-mist">{tile.rule ?? tile.context ?? " "}</div>
      <div className="text-xs font-semibold" style={{ color: tile.met ? color : "#8ba5c9" }}>
        {tile.met ? "● " : "○ "}
        {status}
      </div>
    </li>
  );
}

function Measurements({ data, frame }: { data: Timelapse; frame: Frame }) {
  const { behaviour, channel, is_incident } = frame.focus;
  const check = data.behaviour_names[behaviour].toLowerCase();
  const name = data.channel_cols[channel];
  return (
    <section className="panel">
      <h3 className="panel-title mb-3">
        {is_incident
          ? `What the ${check} check measures on ${name} right now`
          : `No incident in this window. Closest any channel comes to a condition: ${check} on ${name}`}
      </h3>
      <ul className="grid grid-cols-[repeat(auto-fit,minmax(11rem,1fr))] gap-2">
        {frame.tiles.map((tile) => (
          <MeasurementTile key={tile.label} tile={tile} />
        ))}
      </ul>
    </section>
  );
}

interface Column {
  title: string;
  value: (m: ChannelMeasure) => number | null;
  show: (v: number) => string;
  hit: (m: ChannelMeasure, rangeThreshold: number) => boolean;
}

const signed = (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`;
const fixed = (digits: number) => (v: number) => v.toFixed(digits);
const share = (v: number) => pct(v);

const COLUMNS: Column[] = [
  { title: "Median |z|", value: (m) => m.median_abs_z, show: fixed(2), hit: (m) => m.median_abs_z >= m.thresholds.spoof_level },
  { title: "Peak |z|", value: (m) => m.max_abs_z, show: fixed(2), hit: (m, range) => m.max_abs_z > range },
  { title: "Jitter σ", value: (m) => m.jitter, show: fixed(3), hit: () => false },
  { title: "Repeated", value: (m) => m.repeat_frac, show: share, hit: (m) => m.repeat_frac >= m.thresholds.repeat_frac },
  { title: "Missing", value: (m) => m.missing_frac, show: share, hit: (m) => m.missing_frac >= m.thresholds.missing_frac },
  { title: "Ramp σ", value: (m) => m.net_change, show: signed, hit: (m) => Math.abs(m.net_change) >= m.thresholds.drift_net },
  { title: "Trend R²", value: (m) => m.trend_r2, show: fixed(2), hit: (m) => m.trend_r2 >= m.thresholds.drift_r2 },
  { title: "HF energy σ", value: (m) => m.hf_std, show: fixed(2), hit: (m) => m.hf_std >= m.thresholds.hf_std },
  {
    title: "Single-tone share",
    value: (m) => m.hf_concentration,
    show: share,
    hit: (m) => m.hf_std >= m.thresholds.hf_std && m.hf_concentration >= m.thresholds.periodic_concentration,
  },
  { title: "Copied", value: (m) => m.replay_frac, show: share, hit: (m) => m.replay_frac > 0 },
];

function ChannelTable({ data, frame }: { data: Timelapse; frame: Frame }) {
  const found = new Map(frame.findings.map((f) => [f.channel, f]));
  return (
    <section className="panel">
      <h3 className="panel-title mb-2">Every behaviour measurement for this window</h3>
      <p className="hint mb-2">Red cells cross their threshold.</p>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Channel</th>
              <th scope="col">Finding</th>
              {COLUMNS.map((c) => (
                <th key={c.title} scope="col">{c.title}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.channel_cols.map((name, i) => {
              const measure = frame.channels[i];
              const finding = found.get(name);
              return (
                <tr key={name}>
                  <td className={i === frame.focus.channel ? "bg-beam/20 font-bold" : undefined}>{name}</td>
                  <td className={finding ? "hit" : undefined}>
                    {finding ? data.behaviour_names[finding.behaviour] : "none"}
                  </td>
                  {COLUMNS.map((c) => {
                    const v = c.value(measure);
                    return (
                      <td key={c.title} className={c.hit(measure, data.range_threshold) ? "hit" : undefined}>
                        {v === null ? "n/a" : c.show(v)}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="hint mt-2">
        Values are relative to the window&apos;s context baseline, in units where healthy sensor noise is about 0.07.
        Thresholds are calibrated per channel (peak |z| above {data.range_threshold} for the range rule). Copied is the
        share of 8-sample chunks that exactly repeat earlier telemetry.
      </p>
    </section>
  );
}

export function FrameView({ data, index, playing }: { data: Timelapse; index: number; playing: boolean }) {
  const frame = data.frames[index];
  const seen = data.frames.slice(0, index + 1);
  return (
    <div className="space-y-4">
      <VerdictCard frame={frame} index={index} total={data.frames.length} playing={playing} />
      <Measurements data={data} frame={frame} />
      <div className="grid gap-4 xl:grid-cols-[3fr_2fr]">
        <StreamChart data={data} frame={frame} />
        <WindowChart data={data} frame={frame} />
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <EvidenceChart data={data} frames={seen} frame={frame} />
        <DetectorChart data={data} frames={seen} />
      </div>
      <VerdictRibbon frames={seen} total={data.frames.length} />
      <ChannelTable data={data} frame={frame} />
    </div>
  );
}
