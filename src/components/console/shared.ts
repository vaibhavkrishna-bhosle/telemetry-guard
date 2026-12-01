import type { LogEntry } from "./ConsoleProvider";

/** Which channels the simulator altered; hidden until a mystery window is revealed. */
export function tamperedText({ revealed, response }: LogEntry): string {
  if (!revealed) return "hidden";
  if (response.true_label === "normal") return "none";
  return response.affected ? response.affected.map((c) => `ch_${c}`).join(", ") : "random subset";
}

/** A measurement to `digits` decimals; a dash when there is none. */
export function num(v: number | null | undefined, digits = 3): string {
  return v === null || v === undefined || !Number.isFinite(v) ? "-" : v.toFixed(digits);
}
