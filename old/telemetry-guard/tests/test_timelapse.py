"""Scripted time-lapse scenarios run through the served pipeline."""

import pytest

from src import timelapse as tl


@pytest.mark.parametrize("key", ["replay", "spoofing"])
def test_scenario_attack_is_flagged(small_pipeline, key):
    stream, truth, incidents = tl.build_scenario(small_pipeline, key)
    frames = tl.run_timelapse(small_pipeline, stream, truth, context=tl.scenario_context(small_pipeline))
    inc = incidents.iloc[0]
    during = frames[(frames["t_start"] >= inc["start"]) & (frames["t_end"] <= inc["end"])]
    assert len(during) > 0
    assert (during["verdict"] == "attack").mean() >= 0.5
    # The time-lapse runs in its own session and cleans up after itself.
    assert small_pipeline.history_info(tl.TIMELAPSE_SESSION)["samples"] == 0


def test_condition_rows_use_channel_thresholds(small_pipeline):
    stream, truth, _ = tl.build_scenario(small_pipeline, "drift")
    frames = tl.run_timelapse(small_pipeline, stream, truth, context=tl.scenario_context(small_pipeline))
    f = frames.iloc[0]["channels"][0]
    for behaviour in tl.CONDITIONS:
        rows = tl.condition_rows(behaviour, f)
        assert rows and all("label" in r for r in rows)
        assert 0.0 <= tl.evidence_ratio(behaviour, f) <= 3.0
