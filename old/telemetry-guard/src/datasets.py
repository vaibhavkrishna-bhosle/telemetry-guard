"""Loading real (non-simulated) telemetry.

Two entry points:

``load_telemetry_csv(path)``
    Reads any CSV in the project schema -- ``t`` (optional), ``ch_0 ..
    ch_N`` and an optional ``label`` column (normal / fault / attack) --
    validates it and returns a DataFrame ready for ``train.py`` /
    ``evaluate.py`` (``--data-csv``). Rows without a label are treated as
    normal.

``convert_smap_msl(root, channel_ids, out_csv)``
    Converts NASA's public SMAP / MSL spacecraft anomaly benchmark
    (Hundman et al., KDD 2018, "telemanom") into that schema. Download and
    unpack the dataset yourself; this function only reads local files:

        <root>/train/<chan>.npy      (n, 25) column 0 = telemetry value
        <root>/test/<chan>.npy
        <root>/labeled_anomalies.csv (chan_id, anomaly_sequences, ...)

    Several channels of the same spacecraft are stacked as ``ch_0..`` (cut
    to the shortest one). The benchmark labels *anomalies*, not attacks, so
    labelled ranges map to ``fault`` and the attack class stays empty --
    train/evaluate still run, but attack metrics are undefined on that data.

    CLI: ``python -m src.datasets smap-msl --root DIR --channels P-1 P-2 --out data/external/smap.csv``
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import List, Union

import numpy as np
import pandas as pd

from src.preprocess import LABELS


class DatasetError(ValueError):
    """Raised when an input file does not match the expected schema."""


def load_telemetry_csv(path: Union[str, Path]) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"{path} does not exist")
    df = pd.read_csv(path)
    ch_cols = sorted((c for c in df.columns if str(c).startswith("ch_")), key=lambda c: int(str(c)[3:]))
    if not ch_cols:
        raise DatasetError(f"{path}: no channel columns named ch_0, ch_1, ...")
    expected = [f"ch_{i}" for i in range(len(ch_cols))]
    if ch_cols != expected:
        raise DatasetError(f"{path}: channel columns must be contiguous {expected}, got {ch_cols}")
    for c in ch_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "label" not in df.columns:
        df["label"] = "normal"
    df["label"] = df["label"].fillna("normal").astype(str).str.strip().str.lower()
    bad = sorted(set(df["label"]) - set(LABELS))
    if bad:
        raise DatasetError(f"{path}: unknown label values {bad}; expected {LABELS}")
    if "t" not in df.columns:
        df.insert(0, "t", np.arange(len(df)))
    return df[["t", *ch_cols, "label"]].reset_index(drop=True)


def _parse_ranges(text: str) -> List[List[int]]:
    ranges = ast.literal_eval(text)
    if not isinstance(ranges, list):
        raise DatasetError(f"anomaly_sequences must be a list, got {text!r}")
    return [[int(a), int(b)] for a, b in ranges]


def convert_smap_msl(root: Union[str, Path], channel_ids: List[str], out_csv: Union[str, Path]) -> pd.DataFrame:
    root = Path(root)
    labels_path = root / "labeled_anomalies.csv"
    if not labels_path.exists():
        raise DatasetError(f"{labels_path} not found (download and unpack the SMAP/MSL dataset first)")
    anomalies = pd.read_csv(labels_path)

    series, masks = [], []
    for chan in channel_ids:
        train_p, test_p = root / "train" / f"{chan}.npy", root / "test" / f"{chan}.npy"
        if not train_p.exists() or not test_p.exists():
            raise DatasetError(f"missing {train_p} or {test_p}")
        train, test = np.load(train_p)[:, 0], np.load(test_p)[:, 0]
        values = np.concatenate([train, test]).astype(float)
        mask = np.zeros(len(values), dtype=bool)
        rows = anomalies[anomalies["chan_id"] == chan]
        for text in rows["anomaly_sequences"]:
            for a, b in _parse_ranges(text):  # indices are into the test split, inclusive
                mask[len(train) + a: len(train) + b + 1] = True
        series.append(values)
        masks.append(mask)

    n = min(len(s) for s in series)
    data = {"t": np.arange(n)}
    for i, s in enumerate(series):
        data[f"ch_{i}"] = s[:n]
    anomalous = np.any([m[:n] for m in masks], axis=0)
    data["label"] = np.where(anomalous, "fault", "normal")
    df = pd.DataFrame(data)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def _main() -> None:
    parser = argparse.ArgumentParser(description="Convert external telemetry datasets to the project schema.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("smap-msl", help="NASA SMAP/MSL anomaly benchmark (local files)")
    p.add_argument("--root", required=True, help="folder with train/, test/ and labeled_anomalies.csv")
    p.add_argument("--channels", nargs="+", required=True, help="channel ids, e.g. P-1 P-2 P-3")
    p.add_argument("--out", default="data/external/smap_msl.csv")
    args = parser.parse_args()
    df = convert_smap_msl(args.root, args.channels, args.out)
    print(f"Wrote {args.out}: {len(df)} rows, {df.shape[1] - 2} channels, "
          f"{(df['label'] != 'normal').mean():.1%} anomalous")


if __name__ == "__main__":
    _main()
