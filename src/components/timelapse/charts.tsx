"use client";

import { Ribbon } from "@/components/charts/Bars";
import { LineChart, type Series } from "@/components/charts/LineChart";
import { column, LABEL_HEX } from "@/lib/format";
import type { Frame, Timelapse } from "@/lib/types";

const FOCUS = "#3aa0ff";
const MUTED = "#6b83a8";
const EARLIER = "#e8f2ff";

function incidentSpans(data: Timelapse, withLabels: boolean) {
  const crowded = data.incidents.length > 2;
  return data.incidents.map((inc) => {
    const channels = inc.channel_ids.length >= data.channel_cols.length ? "all" : inc.channels;
    const name = data.behaviour_names[inc.pattern] ?? inc.name;
    return {
      x0: inc.start,
      x1: inc.end,
      color: LABEL_HEX[inc.kind],
      label: withLabels ? (crowded ? name : `${inc.name} (${channels})`) : undefined,
    };
  });
}

export function StreamChart({ data, frame }: { data: Timelapse; frame: Frame }) {
  const focus = frame.focus.channel;
  const series: Series[] = data.channel_cols.map((name, c) => ({
    name,
    values: column(data.stacked.slice(0, frame.t_end), c),
    color: c === focus ? FOCUS : MUTED,
    width: c === focus ? 2 : 1,
    opacity: c === focus ? 1 : 0.65,
  }));
  return (
    <figure className="panel">
      <figcaption>
        <h3 className="panel-title">Whole stream</h3>
        <p className="hint mb-2">
          The blue box is the window being analysed and the bright line is the channel explained below. Each channel is
          scaled to its own sensor noise; true σ values are in the zoomed chart.
        </p>
      </figcaption>
      <LineChart
        label={`Stacked telemetry stream up to step ${frame.t_end}`}
        height={340}
        series={series}
        xDomain={[0, data.stream.length]}
        yDomain={[data.offsets[data.offsets.length - 1] - 3.2, 3.2]}
        yTicks={data.offsets.map((value, c) => ({ value, label: data.channel_cols[c] }))}
        spans={[
          ...incidentSpans(data, true),
          { x0: frame.t_start, x1: frame.t_end, color: FOCUS, opacity: 0.16, outline: true },
        ]}
        xLabel="time step"
        legend={false}
        tooltip={false}
      />
    </figure>
  );
}

export function WindowChart({ data, frame }: { data: Timelapse; frame: Frame }) {
  const { behaviour, channel } = frame.focus;
  const name = data.channel_cols[channel];
  const measure = frame.channels[channel];
  const t0 = frame.t_start;
  const y = column(data.stream.slice(t0, frame.t_end), channel);
  const t = y.map((_, i) => t0 + i);
  const series: Series[] = [{ name: `${name} (this window)`, color: FOCUS, values: y, x: t }];

  if (behaviour === "replay" && measure.replay_lag) {
    const source = t0 - measure.replay_lag;
    if (source >= 0) {
      series.push({
        name: `window received at step ${source}`,
        color: EARLIER,
        dash: "5 4",
        x: t,
        values: column(data.stream.slice(source, source + y.length), channel),
      });
    }
  }
  if (behaviour === "drift") {
    const points = y.flatMap((v, i) => (v === null ? [] : [[t[i], v] as const]));
    if (points.length > 2) {
      const mx = points.reduce((s, p) => s + p[0], 0) / points.length;
      const my = points.reduce((s, p) => s + p[1], 0) / points.length;
      const slope =
        points.reduce((s, p) => s + (p[0] - mx) * (p[1] - my), 0) /
        points.reduce((s, p) => s + (p[0] - mx) ** 2, 0);
      series.push({
        name: "straight-line fit",
        color: LABEL_HEX.fault,
        dash: "5 4",
        x: t,
        values: t.map((x) => my + slope * (x - mx)),
      });
    }
  }

  const finite = series.flatMap((s) => s.values).filter((v): v is number => v !== null);
  const lo = Math.min(-2.5, ...finite.map((v) => v - 0.8));
  const hi = Math.max(2.5, ...finite.map((v) => v + 0.8));

  const range = data.range_threshold;
  const rules = [
    { y: range, color: LABEL_HEX.attack, dash: "2 3", label: `range rule ±${range}σ` },
    { y: -range, color: LABEL_HEX.attack, dash: "2 3" },
  ] as { y: number; color: string; dash: string; label?: string }[];
  const envelope = measure.thresholds.spoof_level;
  if (behaviour === "spoofing" && envelope !== range) {
    rules.push(
      { y: envelope, color: LABEL_HEX.fault, dash: "7 4", label: `physical envelope ±${envelope.toFixed(1)}σ` },
      { y: -envelope, color: LABEL_HEX.fault, dash: "7 4" },
    );
  }

  const ticks =
    behaviour === "dropout"
      ? y.flatMap((v, i) => (v === null ? [{ x: t[i], y: lo + 0.4, color: LABEL_HEX.fault }] : []))
      : [];
  // The stream arrives rounded, so only runs of three or more equal samples count as frozen.
  const same = (i: number, j: number) => y[i] !== undefined && y[i] !== null && y[i] === y[j];
  const dots =
    behaviour === "stuck_at"
      ? y.flatMap((v, i) =>
          v !== null && same(i, i - 1) && (same(i, i - 2) || same(i, i + 1))
            ? [{ x: t[i], y: v, color: LABEL_HEX.fault, r: 2.5 }]
            : [],
        )
      : [];

  const extra: Record<string, string> = {
    dropout: "Amber ticks are missing samples.",
    stuck_at: "Dots mark repeated values.",
    replay: "The dashed line is the earlier window it matches.",
  };

  return (
    <figure className="panel">
      <figcaption>
        <h3 className="panel-title">
          Inside the window: {name}, steps {t0} to {frame.t_end}
        </h3>
        <p className="hint mb-2">Values are z-scores in σ. {extra[behaviour] ?? ""}</p>
      </figcaption>
      <LineChart
        label={`${name} samples inside the current window`}
        height={320}
        series={series}
        xDomain={[t0, frame.t_end - 1]}
        yDomain={[lo, hi]}
        rules={rules}
        ticks={ticks}
        dots={dots}
        yFormat={(v) => `${v}σ`}
        xLabel="time step"
        legend
      />
    </figure>
  );
}

export function EvidenceChart({ data, frames, frame }: { data: Timelapse; frames: Frame[]; frame: Frame }) {
  const focus = frame.focus.behaviour;
  const x = frames.map((f) => f.t_end);
  // The highlighted behaviour is drawn last so it sits on top.
  const order = [...data.behaviours].sort((a, b) => Number(a === focus) - Number(b === focus));
  const series: Series[] = order.map((b) => ({
    name: data.behaviour_names[b],
    x,
    values: frames.map((f) => f.evidence[b]),
    color: b === focus ? FOCUS : MUTED,
    width: b === focus ? 3 : 1.2,
    opacity: b === focus ? 1 : 0.4,
  }));
  return (
    <figure className="panel">
      <figcaption>
        <h3 className="panel-title">Behaviour evidence over time</h3>
        <p className="hint mb-2">
          Evidence divided by threshold, best channel. {data.behaviour_names[focus]} is highlighted; hover to read the
          others.
        </p>
      </figcaption>
      <LineChart
        label={`Behaviour evidence over time, ${data.behaviour_names[focus]} highlighted`}
        height={230}
        series={series}
        xDomain={[0, data.stream.length]}
        yDomain={[0, 3]}
        spans={incidentSpans(data, false)}
        rules={[{ y: 1, color: "#e8f2ff", label: "condition met ↑" }]}
        dots={[{ x: frame.t_end, y: frame.evidence[focus], color: FOCUS, r: 3.5 }]}
        xLabel="time step (window end)"
        legend={false}
      />
    </figure>
  );
}

const DETECTORS = [
  ["statistical", "Statistical deviation", "var(--series-1)"],
  ["rule", "Safety rule layer", "var(--series-2)"],
  ["lstm_fault", "LSTM P(fault)", "var(--series-3)"],
  ["lstm_attack", "LSTM P(attack)", "var(--series-4)"],
] as const;

export function DetectorChart({ data, frames }: { data: Timelapse; frames: Frame[] }) {
  const x = frames.map((f) => f.t_end);
  const last = frames[frames.length - 1];
  return (
    <figure className="panel">
      <figcaption>
        <h3 className="panel-title">Detector outputs</h3>
        <p className="hint mb-2">Scores from 0 to 1, plotted at the end of each window.</p>
      </figcaption>
      <LineChart
        label="Detector scores over time"
        height={230}
        series={DETECTORS.map(([key, name, color]) => ({ name, color, x, values: frames.map((f) => f[key]) }))}
        xDomain={[0, data.stream.length]}
        yDomain={[0, 1.04]}
        spans={incidentSpans(data, false)}
        dots={DETECTORS.map(([key, , color]) => ({ x: last.t_end, y: last[key], color }))}
        xLabel="time step (window end)"
      />
    </figure>
  );
}

export function VerdictRibbon({ frames, total }: { frames: Frame[]; total: number }) {
  return (
    <section className="panel">
      <h3 className="panel-title mb-2">Truth against verdict</h3>
      <Ribbon
        label="Ground truth and verdict for every window analysed so far"
        total={total}
        tracks={[
          { name: "Truth", cells: frames.map((f) => f.true_label) },
          { name: "Verdict", cells: frames.map((f) => f.verdict) },
        ]}
      />
    </section>
  );
}
