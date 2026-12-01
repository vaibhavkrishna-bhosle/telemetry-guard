"""Shared fixtures: a small model trained once per test session."""

import logging

import pytest


@pytest.fixture(scope="session")
def small_artifacts(tmp_path_factory):
    """Train a tiny pipeline (2 short simulated streams) into a temp folder."""
    from src import train

    logging.getLogger("telemetry_guard").setLevel(logging.WARNING)
    out = tmp_path_factory.mktemp("artifacts")
    data = tmp_path_factory.mktemp("data")
    meta = train.main(n_steps=4000, stream_seeds=[42, 1042], artifacts_dir=out, data_dir=data)
    return out, meta


@pytest.fixture(scope="session")
def small_pipeline(small_artifacts):
    from src.serve import Pipeline

    return Pipeline(small_artifacts[0])
