"use client";

import { useState } from "react";
import { useWidth } from "./useWidth";

export interface Series {
  name: string;
  color: string;
  values: (number | null)[];
  /** x of each value; defaults to its index. */
  x?: number[];
  dash?: string;
  width?: number;
  opacity?: number;
}

interface Props {
  series: Series[];
  label: string;
  height?: number;
  xDomain?: [number, number];
  yDomain: [number, number];
  /** Shaded x ranges, e.g. injected incidents or the window being analysed. */
  spans?: { x0: number; x1: number; color: string; opacity?: number; label?: string; outline?: boolean }[];
  /** Shaded y range, e.g. the healthy band of a sensor. */
  band?: { lo: number; hi: number; color: string };
  rules?: { y: number; color: string; label?: string; dash?: string }[];
  dots?: { x: number; y: number; color: string; r?: number }[];
  /** Short vertical marks, e.g. missing samples. */
  ticks?: { x: number; y: number; color: string }[];
  yTicks?: { value: number; label: string }[];
  yFormat?: (v: number) => string;
  xLabel?: string;
  legend?: boolean;
  tooltip?: boolean;
}

function niceTicks(lo: number, hi: number, count: number): number[] {
  const span = hi - lo || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Number(v.toFixed(6)));
  return out;
}

export function LineChart({
  series,
  label,
  height = 200,
  xDomain,
  yDomain,
  spans = [],
  band,
  rules = [],
  dots = [],
  ticks = [],
  yTicks,
  yFormat = (v) => String(v),
  xLabel,
  legend,
  tooltip = true,
}: Props) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);

  const left = yTicks?.length === 0 ? 4 : 44;
  const right = 8;
  const top = spans.some((s) => s.label) ? 18 : 8;
  const bottom = xLabel ? 34 : 20;
  const plotW = Math.max(width - left - right, 10);
  const plotH = height - top - bottom;

  const xs = series.flatMap((s) => s.x ?? [0, s.values.length - 1]);
  const [x0, x1] = xDomain ?? [Math.min(...xs, 0), Math.max(...xs, 1)];
  const [y0, y1] = yDomain;
  const sx = (v: number) => left + ((v - x0) / (x1 - x0 || 1)) * plotW;
  const sy = (v: number) => top + plotH - ((v - y0) / (y1 - y0 || 1)) * plotH;
  const clampY = (v: number) => Math.min(Math.max(sy(v), top), top + plotH);

  const path = (s: Series) => {
    let d = "";
    let pen = false;
    s.values.forEach((v, i) => {
      if (v === null || !Number.isFinite(v)) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${sx(s.x ? s.x[i] : i).toFixed(1)} ${clampY(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };

  // Value of each series nearest to the hovered x.
  const readout =
    hover === null
      ? []
      : series.flatMap((s) => {
          let best = -1;
          let dist = Infinity;
          s.values.forEach((_, i) => {
            const d = Math.abs((s.x ? s.x[i] : i) - hover);
            if (d < dist) {
              dist = d;
              best = i;
            }
          });
          if (best < 0 || dist > Math.max((x1 - x0) / 40, 16)) return [];
          return [{ name: s.name, color: s.color, value: s.values[best] }];
        });

  const yAxis = yTicks ?? niceTicks(y0, y1, 4).map((value) => ({ value, label: yFormat(value) }));
  const showLegend = legend ?? series.length > 1;

  return (
    <div ref={ref} className="relative w-full">
      {showLegend && (
        <ul className="mb-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-mist">
          {series.map((s) => (
            <li key={s.name} className="flex items-center gap-1.5">
              <svg width="18" height="6" aria-hidden>
                <line x1="0" y1="3" x2="18" y2="3" stroke={s.color} strokeWidth="2.5" strokeDasharray={s.dash} />
              </svg>
              {s.name}
            </li>
          ))}
        </ul>
      )}
      {width > 0 && (
        <svg
          width={width}
          height={height}
          role="img"
          aria-label={label}
          className="block text-[10px]"
          onPointerMove={(e) => {
            if (!tooltip) return;
            const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
            const v = x0 + ((px - left) / plotW) * (x1 - x0);
            setHover(v >= x0 && v <= x1 ? Math.round(v) : null);
          }}
          onPointerLeave={() => setHover(null)}
        >
          {yAxis.map((t) => (
            <g key={t.value}>
              <line x1={left} x2={left + plotW} y1={sy(t.value)} y2={sy(t.value)} stroke="#5a9bef" strokeOpacity="0.12" />
              <text x={left - 6} y={sy(t.value) + 3} textAnchor="end" fill="#8ba5c9">
                {t.label}
              </text>
            </g>
          ))}
          {niceTicks(x0, x1, Math.max(Math.floor(plotW / 80), 2)).map((v) => (
            <text key={v} x={sx(v)} y={top + plotH + 14} textAnchor="middle" fill="#8ba5c9">
              {v}
            </text>
          ))}
          {xLabel && (
            <text x={left + plotW / 2} y={height - 3} textAnchor="middle" fill="#8ba5c9">
              {xLabel}
            </text>
          )}
          {band && (
            <rect
              x={left}
              width={plotW}
              y={clampY(band.hi)}
              height={Math.max(clampY(band.lo) - clampY(band.hi), 1)}
              fill={band.color}
              fillOpacity="0.16"
            />
          )}
          {spans.map((s, i) => {
            const a = sx(Math.max(s.x0, x0));
            const b = sx(Math.min(s.x1, x1));
            if (b <= a) return null;
            return (
              <g key={`${s.x0}-${i}`}>
                <rect
                  x={a}
                  width={b - a}
                  y={top}
                  height={plotH}
                  fill={s.color}
                  fillOpacity={s.opacity ?? 0.13}
                  stroke={s.outline ? s.color : undefined}
                  strokeWidth={s.outline ? 1.5 : undefined}
                />
                {s.label && (
                  <text x={Math.min(Math.max((a + b) / 2, left + 30), left + plotW - 30)} y={11} textAnchor="middle" fill={s.color} fontWeight="600">
                    {s.label}
                  </text>
                )}
              </g>
            );
          })}
          {rules
            .filter((r) => r.y >= y0 && r.y <= y1)
            .map((r) => (
              <g key={r.y}>
                <line x1={left} x2={left + plotW} y1={sy(r.y)} y2={sy(r.y)} stroke={r.color} strokeDasharray={r.dash ?? "5 4"} />
                {r.label && (
                  <text x={left + 4} y={sy(r.y) - 4} fill={r.color}>
                    {r.label}
                  </text>
                )}
              </g>
            ))}
          {series.map((s) => (
            <path
              key={s.name}
              d={path(s)}
              fill="none"
              stroke={s.color}
              strokeWidth={s.width ?? 2}
              strokeOpacity={s.opacity ?? 1}
              strokeDasharray={s.dash}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          ))}
          {dots.map((d, i) => (
            <circle key={i} cx={sx(d.x)} cy={clampY(d.y)} r={d.r ?? 3} fill={d.color} />
          ))}
          {ticks.map((t, i) => (
            <rect key={i} x={sx(t.x) - 1} y={clampY(t.y) - 7} width="2" height="14" fill={t.color} />
          ))}
          {hover !== null && (
            <line x1={sx(hover)} x2={sx(hover)} y1={top} y2={top + plotH} stroke="#bcdcff" strokeOpacity="0.55" />
          )}
        </svg>
      )}
      {hover !== null && readout.length > 0 && (
        <div
          className="pointer-events-none absolute top-1 z-10 rounded-md border border-edge bg-space/95 px-2 py-1 text-xs shadow-lg"
          style={sx(hover) > width / 2 ? { right: width - sx(hover) + 8 } : { left: sx(hover) + 8 }}
        >
          <div className="text-mist">step {hover}</div>
          {readout.map((r) => (
            <div key={r.name} className="flex items-center gap-1.5 whitespace-nowrap">
              <span className="size-2 rounded-full" style={{ background: r.color }} />
              <span className="text-mist">{r.name}</span>
              <strong>{r.value === null ? "missing" : Number(r.value.toFixed(3))}</strong>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
