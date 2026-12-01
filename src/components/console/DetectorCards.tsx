import { Meter } from "@/components/charts/Bars";
import { cap, LABEL_HEX, LABELS, pct } from "@/lib/format";
import type { Diagnosis, Label } from "@/lib/types";

function Card({
  title,
  subtitle,
  headline,
  color,
  children,
}: {
  title: string;
  subtitle: string;
  headline: string;
  color: string;
  children: React.ReactNode;
}) {
  return (
    <article className="panel border-t-4" style={{ borderTopColor: color }}>
      <h3 className="panel-title">{title}</h3>
      <p className="hint min-h-[2.4rem]">{subtitle}</p>
      <div className="font-display my-2 text-2xl font-semibold" style={{ color }}>{headline}</div>
      {children}
    </article>
  );
}

function Stat({ name, value }: { name: string; value: string }) {
  return (
    <div className="row">
      <span>{name}</span>
      <span>{value}</span>
    </div>
  );
}

const severity = (score: number, faultAbove: number): Label =>
  score > 0.4 ? "attack" : score > faultAbove ? "fault" : "normal";

/** What each of the four detectors reported for one window. */
export function DetectorCards({ d }: { d: Diagnosis }) {
  const stat = d.statistical_details;
  const rule = d.rule_details;
  const seq = d.sequence_details;
  const fv = d.fusion_details.feature_vector;
  const fused = d.fusion_details.probabilities;
  const top = LABELS.reduce((a, b) => (seq.probs[b] > seq.probs[a] ? b : a));
  const fired = (on: boolean) => (on ? "Fired" : "OK");
  const replay = rule.replay_triggered
    ? `${pct(rule.replay_score)} copied, lag ${rule.replay_lag}`
    : rule.replay_mode === "stream"
      ? "no copy found"
      : "no history";
  const agrees = d.verdict.agrees_with_behaviour ?? true;

  return (
    <section aria-labelledby="detector-reports" className="space-y-2">
      <h2 id="detector-reports" className="panel-title">What each detector reported</h2>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card
          title="1. Statistical detector"
          subtitle="Deviation from the context baseline, in multiples of the normal spread seen in training."
          headline={`${stat.score.toFixed(3)} / 1`}
          color={LABEL_HEX[severity(stat.score, 0.15)]}
        >
          <Stat name="Mean deviation" value={`${stat.mean_abs_z.toFixed(2)}×`} />
          <Stat name="Peak deviation" value={`${stat.max_abs_z.toFixed(2)}×`} />
          <Stat name="EWMA residual" value={`${stat.ewma_score.toFixed(2)}×`} />
          <Stat name="Calibrated scale" value={stat.scale.toFixed(2)} />
        </Card>
        <Card
          title="2. Safety rule layer"
          subtitle="Physical range limits, step-jump thresholds, and stream replay search."
          headline={`${rule.score.toFixed(3)} / 1`}
          color={LABEL_HEX[severity(rule.score, 0.1)]}
        >
          <Stat name="Out of range (above 5σ)" value={fired(rule.range_triggered)} />
          <Stat name="Peak" value={`${rule.max_abs_val.toFixed(1)}σ`} />
          <Stat name="Step jump (above 6σ)" value={fired(rule.jump_triggered)} />
          <Stat name="Largest step" value={`${rule.max_step_jump.toFixed(1)}σ`} />
          <Stat name="Replay (exact copy)" value={fired(rule.replay_triggered)} />
          <Stat name="Match" value={replay} />
        </Card>
        <Card
          title="3. Sequence model (LSTM)"
          subtitle={`Learned temporal transitions across time steps (${seq.backend ?? "torch"}).`}
          headline={`Top: ${top}`}
          color={LABEL_HEX[top]}
        >
          <ul className="space-y-3">
            {LABELS.map((l) => (
              <li key={l}>
                <div className="mb-1 flex justify-between text-xs">
                  <span className="text-mist">{cap(l)}</span>
                  <strong>{pct(seq.probs[l], 1)}</strong>
                </div>
                <Meter label={`LSTM probability of ${l}`} value={seq.probs[l]} color={LABEL_HEX[l]} />
              </li>
            ))}
          </ul>
        </Card>
        <Card
          title="4. Fusion classifier"
          subtitle="Calibrated boosting over detector scores and behaviour features. Its probability is the verdict."
          headline={`${cap(d.model_label)} (${pct(d.model_confidence)})`}
          color={LABEL_HEX[d.model_label]}
        >
          <Stat name="Statistical / rule score" value={`${fv[0].toFixed(3)} / ${fv[4].toFixed(3)}`} />
          <Stat name="LSTM P(n / f / a)" value={`${fv[1].toFixed(2)} / ${fv[2].toFixed(2)} / ${fv[3].toFixed(2)}`} />
          <Stat name="Fused P(n / f / a)" value={LABELS.map((l) => (fused[l] ?? 0).toFixed(2)).join(" / ")} />
          <Stat name="Behaviour scan agrees" value={agrees ? "Yes" : "No"} />
        </Card>
      </div>
    </section>
  );
}
