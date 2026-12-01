"use client";

import { useState } from "react";
import { BarList } from "@/components/charts/Bars";
import { LineChart } from "@/components/charts/LineChart";
import { extent, LABEL_HEX, pct, sensor } from "@/lib/format";
import type { AbnormalValues, Diagnosis, Label } from "@/lib/types";
import { num } from "./shared";

const deviation = (v: number | null) => (v === null ? "-" : `${v > 0 ? "+" : ""}${v.toFixed(1)}`);

const unitName = (av: AbnormalValues) => (av.units === "raw" ? "sensor units" : "z");

/** Observed values, the expected healthy band, and the abnormal samples. */
function SensorTrace({ av, start }: { av: AbnormalValues; start: number }) {
  const x = av.values.map((_, i) => start + i);
  const [lo, hi] = extent([...av.values, av.expected_low, av.expected_high], 0.1);
  const abnormal = x.flatMap((t, i) => (av.mask[i] ? [{ t, value: av.values[i] }] : []));
  return (
    <>
      <p className="hint">
        {av.channel} in {unitName(av)}
      </p>
      <LineChart
        label={`${av.channel}: observed values against the healthy range`}
        height={230}
        series={[{ name: av.channel, color: "#c9e2ff", values: av.values, x }]}
        xDomain={[start, start + Math.max(av.values.length - 1, 1)]}
        yDomain={[lo, hi]}
        yFormat={(v) => sensor(v)}
        band={{ lo: av.expected_low, hi: av.expected_high, color: LABEL_HEX.normal }}
        dots={abnormal.flatMap((p) => (p.value === null ? [] : [{ x: p.t, y: p.value, color: LABEL_HEX.attack }]))}
        ticks={abnormal.flatMap((p) =>
          p.value === null ? [{ x: p.t, y: av.expected_value, color: LABEL_HEX.attack }] : [],
        )}
        xLabel="time step"
        legend={false}
      />
      <p className="hint">
        Green band: expected healthy range (baseline ± 3σ sensor noise). Red dots: abnormal samples. Red ticks:
        missing samples.
      </p>
    </>
  );
}

function AbnormalSensors({ list, start }: { list: AbnormalValues[]; start: number }) {
  const [selected, setSelected] = useState(0);
  const av = list[Math.min(selected, list.length - 1)];
  return (
    <div className="space-y-3">
      <h3 className="text-sm font-semibold">Abnormal values of the affected sensors</h3>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              {["Sensor", "Behaviour", "Expected range", "Observed range", "Peak value", "Peak deviation (σ)",
                "Abnormal samples", "Missing", "Abnormal span"].map((h) => <th key={h}>{h}</th>)}
            </tr>
          </thead>
          <tbody>
            {list.map((a) => (
              <tr key={a.channel}>
                <td>{a.channel}</td>
                <td>{a.behaviour_title}</td>
                <td>{sensor(a.expected_low)} to {sensor(a.expected_high)}</td>
                <td>{a.observed_min === null ? "all missing" : `${sensor(a.observed_min)} to ${sensor(a.observed_max)}`}</td>
                <td>{sensor(a.peak.value)} at t={a.peak.t}</td>
                <td>{deviation(a.peak.deviation_sigma)}</td>
                <td>{a.n_abnormal} / {a.n_samples}</td>
                <td>{a.n_missing}</td>
                <td>{a.first_t === null ? "-" : `t=${a.first_t} to ${a.last_t}`}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex flex-wrap gap-2" role="group" aria-label="Sensor to plot">
        {list.map((a) => (
          <button
            key={a.channel}
            type="button"
            className="btn"
            aria-pressed={a.channel === av.channel}
            onClick={() => setSelected(list.indexOf(a))}
          >
            {a.channel}
          </button>
        ))}
      </div>
      <div className="grid items-start gap-4 xl:grid-cols-[3fr_2fr]">
        <div className="min-w-0">
          <SensorTrace av={av} start={start} />
        </div>
        {av.samples.length > 0 && (
          <div className="min-w-0">
            <p className="hint">
              {av.samples.length < av.n_abnormal
                ? `First ${av.samples.length} of ${av.n_abnormal} abnormal samples on ${av.channel}.`
                : `Abnormal samples on ${av.channel}.`}
            </p>
            <div className="table-wrap max-h-64 overflow-auto">
              <table className="table">
                <thead>
                  <tr>
                    <th>Index in window</th>
                    <th>Time step</th>
                    <th>Value</th>
                    <th>Deviation (σ)</th>
                    <th>Missing</th>
                  </tr>
                </thead>
                <tbody>
                  {av.samples.map((s) => (
                    <tr key={s.index}>
                      <td>{s.index}</td>
                      <td>{s.t}</td>
                      <td>{sensor(s.value)}</td>
                      <td>{deviation(s.deviation_sigma)}</td>
                      <td>{s.missing ? "yes" : "no"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

/** Why the model decided this: the `xai` block of a diagnosis. */
export function XaiSection({ d }: { d: Diagnosis }) {
  const xai = d.xai;
  if (!xai) return null;
  const label: Label = xai.label;
  const cf = xai.counterfactual;
  const sensors = [...xai.sensor_attribution].sort((a, b) => b.contribution - a.contribution);
  const detectors = [...xai.detector_attribution].sort((a, b) => b.contribution - a.contribution);

  return (
    <section className="panel space-y-4" aria-labelledby="xai">
      <div>
        <h2 id="xai" className="panel-title">Explainable AI: why the model decided this</h2>
        <p className="hint max-w-4xl">
          Sensors are replaced by healthy noise at their baseline and the whole pipeline (all detectors and the fusion
          model) is run again. A sensor&apos;s contribution averages the probability lost when only it is healed and the
          probability gained when only it stays abnormal (an approximate Shapley value).
        </p>
      </div>
      <ul className="list-disc space-y-1 pl-5 text-sm leading-relaxed">
        {xai.narrative.map((line) => <li key={line}>{line}</li>)}
      </ul>

      <div className="grid items-start gap-4 lg:grid-cols-2">
        <div className="min-w-0 rounded-lg bg-sunk/70 p-3">
          <h3 className="text-sm font-semibold">
            Affected sensor: <span style={{ color: LABEL_HEX[label] }}>{xai.primary_sensor ?? "none"}</span>
          </h3>
          <p className="hint mb-3">Contribution of each sensor to P({label}).</p>
          <BarList
            label={`Sensor contribution to P(${label})`}
            color={LABEL_HEX[label]}
            items={sensors.map((s) => ({
              name: s.channel,
              value: s.contribution,
              detail: `${s.channel}: P(${label}) ${pct(s.p_label_without)} when healed, ${pct(s.p_label_alone)} when only it is abnormal. Behaviour: ${s.behaviour ?? "none"}`,
            }))}
          />
          <div className="table-wrap mt-3">
            <table className="table">
              <thead>
                <tr>
                  <th>Sensor</th>
                  <th>P({label}) healed</th>
                  <th>Only this abnormal</th>
                  <th>Behaviour</th>
                </tr>
              </thead>
              <tbody>
                {sensors.map((s) => (
                  <tr key={s.channel}>
                    <td>{s.channel}</td>
                    <td>{pct(s.p_label_without)}</td>
                    <td>{pct(s.p_label_alone)}</td>
                    <td>{s.behaviour ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="min-w-0 rounded-lg bg-sunk/70 p-3">
          <h3 className="text-sm font-semibold">Which detectors drove the fusion model</h3>
          <p className="hint mb-3">Drop in P({label}) without each one.</p>
          <BarList
            label={`Drop in P(${label}) without each detector`}
            color="#3987e5"
            items={detectors.map((x) => ({ name: x.detector, value: x.contribution }))}
          />
        </div>
      </div>

      {cf && (
        <p
          className="rounded-lg border px-3 py-2 text-sm leading-relaxed"
          style={{
            borderColor: cf.achieved ? LABEL_HEX.normal : "#3aa0ff",
            background: cf.achieved ? `${LABEL_HEX.normal}14` : "#3aa0ff14",
          }}
        >
          <strong>Counterfactual:</strong> {cf.text}
        </p>
      )}

      {xai.abnormal_values.length > 0 && <AbnormalSensors list={xai.abnormal_values} start={d.t_start} />}

      {xai.feature_attribution.length > 0 && (
        <details>
          <summary>Fusion-model feature attribution</summary>
          <div className="table-wrap mt-2">
            <table className="table">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Value</th>
                  <th>Healthy reference</th>
                  <th>Drop in P({label})</th>
                </tr>
              </thead>
              <tbody>
                {xai.feature_attribution.map((f) => (
                  <tr key={f.feature}>
                    <td>{f.description}</td>
                    <td>{num(f.value)}</td>
                    <td>{num(f.reference)}</td>
                    <td>{num(f.contribution)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="hint mt-2">
            Each feature is swapped for its value on the fully healthy version of this window; the change in P({label}) is
            its contribution. Negative values pushed the model away from {label}.
          </p>
        </details>
      )}
    </section>
  );
}
