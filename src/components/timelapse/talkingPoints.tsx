/** What to point out while each scenario plays. `**text**` marks bold. */
const TALKING_POINTS: Record<string, string> = {
  full_pass:
    "Switch to a single situation to slow down on one incident. Here, compare how differently the detectors react: spoofing moves everything, replay moves almost nothing except the replay rule.",
  drift:
    "Watch **Ramp across window** and **R²** climb as the window slides into the ramp. Drift is declared once both clear their thresholds. When the sensor snaps back, the window holds half ramp and half baseline, R² collapses and the verdict briefly misses. The statistical score lags behind it.",
  stuck_at:
    "The level stays normal, so the statistical score and the rule layer barely move. Only **Identical consecutive samples** gives it away, and it needs ≥ 80% of the window frozen. That is why detection starts several windows after the freeze.",
  dropout:
    "In the zoomed window the missing samples appear as amber ticks. **Missing / zeroed samples** crosses 20% almost immediately. Note the pipeline interpolates the gap, so the models see a smooth line, but the raw-stream check still catches it.",
  noise_spike:
    "**High-frequency energy** jumps far above 0.35σ, while **Power in a single tone** stays low: the energy is spread across all frequencies, which is random degradation, not a crafted signal. Compare with the injection scenario, where the same energy sits in one tone.",
  spoofing:
    "**Median level** leaps past the 4σ physical envelope and the range rule (> 5σ) fires. Jitter drops far below natural sensor noise because the fake value is too steady. Every detector agrees.",
  injection:
    "**High-frequency energy** rises like in a noise burst, but **Power in a single tone** is high, so it is one structured tone, i.e. a deliberate signal. The fusion model alone is unsure here, which is why the explicit behaviour check exists.",
  replay:
    "The replayed signal looks perfectly healthy: no level, noise or tone changes. In the zoomed view the dashed line is the window received earlier, and it lies exactly on top of the current one. The **distance to the closest earlier window** drops to ~0, far below what sensor noise allows.",
};

export function TalkingPoints({ scenario }: { scenario: string }) {
  const text = TALKING_POINTS[scenario];
  if (!text) return null;
  return (
    <details className="panel" open>
      <summary>What to point out in this situation</summary>
      <p className="mt-2 max-w-3xl text-sm leading-relaxed text-ice/90">
        {text.split("**").map((part, i) => (i % 2 ? <strong key={i}>{part}</strong> : part))}
      </p>
    </details>
  );
}
