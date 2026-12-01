import { LABEL_HEX } from "@/lib/format";
import type { Label } from "@/lib/types";

/** Horizontal bars with the value written beside each one. */
export function BarList({
  items,
  color,
  label,
}: {
  items: { name: string; value: number; detail?: string }[];
  color: string;
  label: string;
}) {
  const max = Math.max(...items.map((i) => Math.abs(i.value)), 1e-9);
  return (
    <ul aria-label={label} className="space-y-2">
      {items.map((item) => (
        <li key={item.name} title={item.detail} className="grid grid-cols-[minmax(0,9rem)_1fr_3.6rem] items-center gap-2 text-xs">
          <span className="truncate text-mist">{item.name}</span>
          <span className="h-2 rounded-r bg-white/5">
            <span
              className="block h-full rounded-r"
              style={{ width: `${(Math.abs(item.value) / max) * 100}%`, background: item.value < 0 ? "#6b83a8" : color }}
            />
          </span>
          <strong className="text-right">{(item.value * 100).toFixed(1)}%</strong>
        </li>
      ))}
    </ul>
  );
}

/** A 0-1 score as a thin meter. */
export function Meter({ value, color = "#3aa0ff", label }: { value: number; color?: string; label: string }) {
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={1}
      aria-valuenow={value}
      className="h-1.5 overflow-hidden rounded-full bg-white/8"
    >
      <div className="h-full rounded-full" style={{ width: `${Math.min(value, 1) * 100}%`, background: color }} />
    </div>
  );
}

/** Rows of labelled cells over time, e.g. truth against verdict. */
export function Ribbon({
  tracks,
  total,
  label,
}: {
  tracks: { name: string; cells: Label[] }[];
  total: number;
  label: string;
}) {
  return (
    <div aria-label={label} className="space-y-1">
      {tracks.map((track) => (
        <div key={track.name} className="grid grid-cols-[4.5rem_1fr] items-center gap-2 text-xs text-mist">
          <span>{track.name}</span>
          <div className="flex h-4 overflow-hidden rounded bg-white/5">
            {track.cells.map((cell, i) => (
              <span
                key={i}
                title={`window ${i + 1}: ${cell}`}
                style={{ width: `${100 / Math.max(total, 1)}%`, background: LABEL_HEX[cell] }}
              />
            ))}
          </div>
        </div>
      ))}
      <div className="flex justify-end gap-4 pt-1 text-xs">
        {(Object.keys(LABEL_HEX) as Label[]).map((l) => (
          <span key={l} className="chip" style={{ color: LABEL_HEX[l] }}>
            <span className="text-mist">{l}</span>
          </span>
        ))}
      </div>
    </div>
  );
}
