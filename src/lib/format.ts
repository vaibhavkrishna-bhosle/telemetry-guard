import type { Label, Matrix } from "./types";

export const LABEL_HEX: Record<Label, string> = {
  normal: "#2ee6a0",
  fault: "#ffb02e",
  attack: "#ff4d6a",
};

export const LABEL_TEXT: Record<Label, string> = {
  normal: "Normal telemetry",
  fault: "Equipment or sensor fault",
  attack: "Cyber attack",
};

export const LABELS: Label[] = ["normal", "fault", "attack"];

export const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

export const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;

/** A sensor value with a sensible number of digits for its size. */
export function sensor(v: number | null): string {
  if (v === null) return "missing";
  const a = Math.abs(v);
  if (a >= 1000) return Math.round(v).toLocaleString("en-US");
  if (a >= 10) return v.toFixed(1);
  return a < 1 ? v.toPrecision(3) : v.toFixed(2);
}

export const column = (m: Matrix, c: number) => m.map((row) => row[c]);

/** [min, max] of the finite values, padded; falls back when there are none. */
export function extent(values: (number | null)[], pad = 0.08): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (v === null || !Number.isFinite(v)) continue;
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  if (lo === Infinity) return [-1, 1];
  const margin = (hi - lo) * pad || Math.abs(hi) * pad || 1;
  return [lo - margin, hi + margin];
}
