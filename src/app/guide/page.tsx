import type { Metadata } from "next";

export const metadata: Metadata = { title: "How it works | telemetry-guard" };

const STAGES: [string, string[]][] = [
  [
    "Preprocessing",
    [
      "Z-score normalisation fitted only on normal rows of the training period: z = (x − μ) / σ.",
      "Missing samples are forward-filled in real time and tracked in a missing-sample mask; values are clipped at ±10σ.",
      "Each window is expressed relative to the median of the 256 samples received before it, so slow orbital or thermal wander is not mistaken for an anomaly.",
    ],
  ],
  [
    "Behaviour analysis",
    [
      "Looks per channel for missing or zeroed samples, frozen values, implausible or unnaturally smooth levels, linear ramps, broadband or single-tone high-frequency energy, and exact copies of earlier telemetry.",
      "Thresholds are calibrated for each sensor on normal training data. The measurements also feed the fusion model.",
    ],
  ],
  [
    "Statistical detector",
    [
      "Measures mean deviation, peak deviation and the shift of an EWMA residual from the baseline.",
      "The result is mapped to a score between 0 and 1: 1 − exp(−raw / scale).",
    ],
  ],
  [
    "Safety rule layer",
    [
      "Range check for implausible out-of-range values (more than 5σ).",
      "Jump check for step-to-step changes no physical sensor makes (more than 6σ).",
      "Replay search: every 8-sample chunk of every channel is compared with all earlier stream positions.",
    ],
  ],
  [
    "Sequence model (LSTM)",
    ["A single-layer PyTorch LSTM with 64 hidden units over relative values, first differences and the missing mask."],
  ],
  [
    "Fusion classifier",
    [
      "Gradient-boosted trees over the detector scores and behaviour features, trained on out-of-fold outputs and probability-calibrated.",
      "Its label and probability are the verdict you see.",
    ],
  ],
];

const SIGNATURES: [string, string, string, string][] = [
  ["Fault", "Drift", "Slow sensor calibration decay, a gradual ramp", "Linear trend, R² ≥ 0.8"],
  ["Fault", "Stuck-at", "Sensor hardware frozen at a constant", "At least 80% identical samples"],
  ["Fault", "Dropout", "Signal lost: zeros or missing packets", "At least 20% missing or zeroed"],
  ["Fault", "Noise spike", "Burst of variance from heat or interference", "Broadband high-frequency energy"],
  ["Attack", "Spoofing", "Attacker overrides the reading, far outside its range", "Implausible or too-smooth level"],
  ["Attack", "Replay", "Attacker re-sends recorded telemetry", "Exact copy of earlier telemetry"],
  ["Attack", "Injection", "Unauthorised high-frequency payload", "One sharp high-frequency tone"],
];

export default function GuidePage() {
  return (
    <>
      <header>
        <h1 className="text-2xl font-semibold">How a window is judged</h1>
        <p className="hint mt-1 max-w-2xl">
          Cheap, repeatable statistical and rule checks run beside a sequence model. A classifier combines them, and a
          behaviour scan supplies the plain-language evidence.
        </p>
      </header>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <section className="panel" aria-labelledby="stages">
          <h2 id="stages" className="panel-title">The six stages, in order</h2>
          <ol className="mt-3 space-y-4">
            {STAGES.map(([title, points], i) => (
              <li key={title} className="grid grid-cols-[1.75rem_1fr] gap-2">
                <span className="grid size-7 place-items-center rounded-full border border-beam/60 text-xs font-semibold">
                  {i + 1}
                </span>
                <div>
                  <h3 className="text-sm font-semibold">{title}</h3>
                  <ul className="mt-1 space-y-1">
                    {points.map((p) => (
                      <li key={p} className="hint">{p}</li>
                    ))}
                  </ul>
                </div>
              </li>
            ))}
          </ol>
        </section>

        <section className="panel self-start" aria-labelledby="signatures">
          <h2 id="signatures" className="panel-title">Fault patterns and attack signatures</h2>
          <div className="table-wrap mt-3">
            <table className="table">
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Pattern</th>
                  <th>What happens</th>
                  <th>Evidence used</th>
                </tr>
              </thead>
              <tbody>
                {SIGNATURES.map(([kind, pattern, what, evidence]) => (
                  <tr key={pattern}>
                    <td className={kind === "Attack" ? "text-attack" : "text-fault"}>{kind}</td>
                    <td><strong>{pattern}</strong></td>
                    <td className="!whitespace-normal">{what}</td>
                    <td className="!whitespace-normal">{evidence}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </>
  );
}
