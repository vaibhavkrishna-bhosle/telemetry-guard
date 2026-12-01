export type Label = "normal" | "fault" | "attack";

export type Probs = Record<Label, number>;

export type Matrix = (number | null)[][];

export interface Health {
  status: string;
  model_loaded: boolean;
  model_version: string | null;
  detail: string | null;
}

export interface Meta {
  model_version: string | null;
  window_size: number;
  stride: number;
  n_channels: number;
  channel_cols: string[];
  sequence_backend: string | null;
  history_size: number;
  history_capacity: number;
}

export interface History {
  samples: number;
  capacity: number;
}

export interface Finding {
  channel: string;
  category: Label;
  title: string;
  behaviour: string;
  evidence: string;
}

export interface ChannelMeasure {
  channel: string;
  median_abs_z: number;
  max_abs_z: number;
  jitter: number;
  repeat_frac: number;
  missing_frac: number;
  net_change: number;
  trend_r2: number;
  hf_std: number;
  hf_concentration: number;
  hf_peak_cycles: number;
  replay_frac: number;
  replay_lag: number | null;
  thresholds: Record<string, number>;
}

export interface AbnormalValues {
  channel: string;
  behaviour_title: string;
  units: string;
  expected_value: number;
  expected_low: number;
  expected_high: number;
  observed_min: number | null;
  observed_max: number | null;
  peak: { t: number; value: number | null; deviation_sigma: number | null };
  n_abnormal: number;
  n_samples: number;
  n_missing: number;
  first_t: number | null;
  last_t: number | null;
  samples: { index: number; t: number; value: number | null; deviation_sigma: number | null; missing: boolean }[];
  mask: boolean[];
  values: (number | null)[];
}

export interface Xai {
  label: Label;
  primary_sensor: string | null;
  narrative: string[];
  sensor_attribution: {
    channel: string;
    contribution: number;
    p_label_without: number;
    p_label_alone: number;
    behaviour: string | null;
  }[];
  detector_attribution: { detector: string; contribution: number }[];
  feature_attribution: { feature: string; description: string; value: number; reference: number; contribution: number }[];
  counterfactual: { achieved: boolean; text: string } | null;
  abnormal_values: AbnormalValues[];
}

export interface Diagnosis {
  label: Label;
  confidence: number;
  probabilities: Probs;
  t_start: number;
  model_label: Label;
  model_confidence: number;
  verdict: {
    source: string;
    headline: string;
    summary: string;
    model_note: string;
    behaviour_label?: Label;
    agrees_with_behaviour?: boolean;
    why_not: Record<string, string>;
  };
  behaviour: { label: Label; findings: Finding[]; channels: ChannelMeasure[] };
  component_scores: { statistical: number; rule: number; sequence_probs: Probs };
  statistical_details: {
    score: number;
    mean_abs_z: number;
    max_abs_z: number;
    ewma_score: number;
    scale: number;
  };
  rule_details: {
    score: number;
    range_triggered: boolean;
    max_abs_val: number;
    jump_triggered: boolean;
    max_step_jump: number;
    replay_triggered: boolean;
    replay_score: number;
    replay_lag: number | null;
    replay_mode: string;
  };
  sequence_details: { probs: Probs; backend: string | null; anomaly_prob: number };
  fusion_details: { feature_vector: number[]; probabilities: Probs };
  xai: Xai | null;
}

export type Choice =
  | "drift"
  | "stuck_at"
  | "dropout"
  | "noise_spike"
  | "spoofing"
  | "replay"
  | "injection"
  | "normal"
  | "mystery";

export interface SimResponse {
  choice: Choice;
  title: string;
  true_label: Label;
  hidden: boolean;
  affected: number[] | null;
  notes: string[];
  latency_ms: number;
  window: Matrix;
  diagnosis: Diagnosis;
  history: History;
}

export interface Scenario {
  key: string;
  title: string;
  story: string;
}

export interface Incident {
  name: string;
  kind: Label;
  pattern: string;
  start: number;
  end: number;
  channel_ids: number[];
  channels: string;
}

export interface Tile {
  label: string;
  value: string;
  rule: string | null;
  met: boolean | null;
  context: string | null;
  kind: Label;
}

export interface Frame {
  t_start: number;
  t_end: number;
  true_label: Label;
  verdict: Label;
  confidence: number;
  source: string;
  headline: string;
  summary: string;
  model_label: Label;
  statistical: number;
  rule: number;
  lstm_fault: number;
  lstm_attack: number;
  range_rule: boolean;
  jump_rule: boolean;
  replay_rule: boolean;
  findings: { channel: string; behaviour: string; category: Label; evidence: string }[];
  channels: ChannelMeasure[];
  evidence: Record<string, number>;
  focus: { behaviour: string; channel: number; is_incident: boolean };
  tiles: Tile[];
}

export interface Timelapse extends Scenario {
  window_size: number;
  channel_cols: string[];
  behaviours: string[];
  behaviour_names: Record<string, string>;
  range_threshold: number;
  stream: Matrix;
  stacked: Matrix;
  offsets: number[];
  incidents: Incident[];
  frames: Frame[];
}

export interface StreamRow {
  index: number;
  t_start: number;
  injected: "fault" | "attack" | null;
  true_label: Label;
  predicted_label: Label;
  confidence: number;
  statistical: number;
  rule: number;
  sequence: Probs;
  correct: boolean;
}

export type PlayMode = "drift" | "noise_spike" | "spoofing" | "injection";

export interface PlaygroundResult {
  label: Label;
  confidence: number;
  headline: string;
  summary: string;
  scores: { statistical: number; rule: number; sequence_attack: number };
  channel_cols: string[];
  window: Matrix;
}
