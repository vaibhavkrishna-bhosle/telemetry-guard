"""External data loading and the SMAP/MSL converter (synthetic files)."""

import numpy as np
import pandas as pd
import pytest

from src.datasets import DatasetError, convert_smap_msl, load_telemetry_csv


def test_load_telemetry_csv_fills_defaults(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({"ch_0": [1.0, 2.0], "ch_1": [3.0, None]}).to_csv(p, index=False)
    df = load_telemetry_csv(p)
    assert list(df.columns) == ["t", "ch_0", "ch_1", "label"]
    assert (df["label"] == "normal").all()
    assert np.isnan(df.loc[1, "ch_1"])


@pytest.mark.parametrize(
    "frame, match",
    [
        ({"x": [1.0]}, "no channel columns"),
        ({"ch_0": [1.0], "ch_2": [1.0]}, "contiguous"),
        ({"ch_0": [1.0], "label": ["broken"]}, "unknown label"),
    ],
)
def test_load_telemetry_csv_rejects_bad_schema(tmp_path, frame, match):
    p = tmp_path / "bad.csv"
    pd.DataFrame(frame).to_csv(p, index=False)
    with pytest.raises(DatasetError, match=match):
        load_telemetry_csv(p)


def test_convert_smap_msl(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    rng = np.random.default_rng(0)
    for chan, n_train, n_test in (("P-1", 100, 80), ("P-2", 120, 70)):
        np.save(tmp_path / "train" / f"{chan}.npy", rng.normal(size=(n_train, 25)))
        np.save(tmp_path / "test" / f"{chan}.npy", rng.normal(size=(n_test, 25)))
    pd.DataFrame({
        "chan_id": ["P-1", "P-2"],
        "spacecraft": ["SMAP", "SMAP"],
        "anomaly_sequences": ["[[10, 19]]", "[[5, 9]]"],
    }).to_csv(tmp_path / "labeled_anomalies.csv", index=False)
    out = tmp_path / "out.csv"
    df = convert_smap_msl(tmp_path, ["P-1", "P-2"], out)
    assert len(df) == 180  # shortest channel (P-1: 100 + 80)
    assert set(df["label"]) == {"normal", "fault"}
    assert (df["label"] == "fault").sum() == 10 + 5
    assert df.loc[110, "label"] == "fault" and df.loc[109, "label"] == "normal"
    assert load_telemetry_csv(out).shape == df.shape


def test_convert_smap_msl_requires_files(tmp_path):
    with pytest.raises(DatasetError, match="labeled_anomalies"):
        convert_smap_msl(tmp_path, ["P-1"], tmp_path / "x.csv")
