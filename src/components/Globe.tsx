"use client";

import createGlobe from "cobe";
import { useEffect, useRef } from "react";
import { LABEL_HEX } from "@/lib/format";
import type { Label } from "@/lib/types";

export type NodeStatus = Label | "idle";

const IDLE = "#5ab4ff";
// Three tilted orbits shared by the six channel nodes: [x radius, y radius, tilt in degrees].
const ORBITS: [number, number, number][] = [
  [47, 17, -16],
  [45, 24, 22],
  [40, 40, 0],
];

/**
 * The Earth with one orbiting node per sensor channel. The globe and the orbits
 * are decoration; each node's colour is that channel's status in the last verdict.
 */
export function Globe({ channels }: { channels: { name: string; status: NodeStatus; note?: string }[] }) {
  const globeHost = useRef<HTMLDivElement>(null);
  const nodes = useRef<(SVGGElement | null)[]>([]);

  useEffect(() => {
    const host = globeHost.current;
    if (!host) return;
    // The library re-parents its canvas, so React must not own that element.
    const canvas = document.createElement("canvas");
    canvas.style.cssText = "width:100%;height:100%";
    host.appendChild(canvas);
    const size = Math.max(host.clientWidth, 300);
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const globe = createGlobe(canvas, {
      devicePixelRatio: 2,
      width: size * 2,
      height: size * 2,
      phi: 4.2,
      theta: 0.28,
      dark: 1,
      diffuse: 2.2,
      mapSamples: 20000,
      mapBrightness: 7,
      mapBaseBrightness: 0.04,
      baseColor: [0.16, 0.4, 0.85],
      markerColor: [0.4, 0.8, 1],
      glowColor: [0.1, 0.38, 0.85],
      markers: [{ location: [30.9, 75.86], size: 0.06 }],
    });

    let frame = 0;
    let phi = 4.2;
    const start = performance.now();
    const draw = (now: number) => {
      const t = still ? 0 : (now - start) / 1000;
      if (!still) {
        phi += 0.0022;
        globe.update({ phi });
      }
      nodes.current.forEach((node, i) => {
        if (!node) return;
        const [rx, ry, tilt] = ORBITS[i % ORBITS.length];
        const angle = t * (0.11 + (i % 3) * 0.025) + (i % 3) * 0.7 + (i >= 3 ? Math.PI : 0);
        const a = (tilt * Math.PI) / 180;
        const x = rx * Math.cos(angle);
        const y = ry * Math.sin(angle);
        node.setAttribute(
          "transform",
          `translate(${50 + x * Math.cos(a) - y * Math.sin(a)} ${50 + x * Math.sin(a) + y * Math.cos(a)})`,
        );
      });
      if (!still) frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(frame);
      globe.destroy();
      host.replaceChildren();
    };
  }, []);

  return (
    <div className="relative mx-auto aspect-square w-full max-w-[min(30rem,max(18rem,44vh))]">
      <div ref={globeHost} className="absolute inset-[10%]" aria-hidden />
      <svg viewBox="0 0 100 100" className="absolute inset-0 size-full overflow-visible" role="img"
        aria-label={`Sensor channel status: ${channels.map((c) => `${c.name} ${c.status}`).join(", ")}`}>
        {ORBITS.map(([rx, ry, tilt]) => (
          <ellipse key={tilt} cx="50" cy="50" rx={rx} ry={ry} transform={`rotate(${tilt} 50 50)`}
            fill="none" stroke="#5ab4ff" strokeOpacity="0.28" strokeWidth="0.25" strokeDasharray="1.2 1" />
        ))}
        {channels.map((channel, i) => {
          const color = channel.status === "idle" ? IDLE : LABEL_HEX[channel.status];
          const alert = channel.status === "fault" || channel.status === "attack";
          return (
            <g key={channel.name} ref={(el) => { nodes.current[i] = el; }} transform={`translate(${12 + i * 15} 90)`}>
              <title>{`${channel.name}: ${channel.note ?? channel.status}`}</title>
              {alert && <circle r="4.2" fill={color} fillOpacity="0.28" style={{ animation: "orbit-pulse 1.6s ease-in-out infinite" }} />}
              <circle r="1.5" fill={color} stroke="#040b1a" strokeWidth="0.5" />
              <rect x="2.4" y="-2.6" width="11.4" height="5.2" rx="1.4" fill="#040b1a" fillOpacity="0.82" stroke={color} strokeOpacity="0.7" strokeWidth="0.25" />
              <text x="8.1" y="1.1" textAnchor="middle" fontSize="3" fontWeight="600" fill="#e8f2ff">{channel.name}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
