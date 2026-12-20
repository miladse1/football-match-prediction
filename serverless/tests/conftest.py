"""Fixtures for the serverless inference tests.

The real production artifacts live in data/processed/ (never committed), so most
tests export a pipeline trained here, on synthetic rows, with the project's own
model factories. Tests that need the real artifact skip when it is absent.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SERVERLESS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVERLESS_DIR.parent


def make_frame(n: int, seed: int = 0) -> pd.DataFrame:
    """Synthetic training rows. Every value respects the request bounds, so any row is a valid request."""
    from football_pipeline.dataset import FEATURE_COLUMNS

    rng = np.random.default_rng(seed)
    home_elo = rng.normal(1530, 100, n)
    away_elo = rng.normal(1530, 100, n)
    home_points = rng.integers(0, 16, n).astype(float)
    away_points = rng.integers(0, 16, n).astype(float)
    data = {
        "home_win_rate_l5": rng.uniform(0, 1, n),
        "away_win_rate_l5": rng.uniform(0, 1, n),
        "home_goals_scored_avg_l5": rng.uniform(0, 3.5, n),
        "away_goals_scored_avg_l5": rng.uniform(0, 3.5, n),
        "home_goals_conceded_avg_l5": rng.uniform(0, 3.5, n),
        "away_goals_conceded_avg_l5": rng.uniform(0, 3.5, n),
        "home_points_l5": home_points,
        "away_points_l5": away_points,
        "home_gd_l5": rng.integers(-12, 13, n).astype(float),
        "away_gd_l5": rng.integers(-12, 13, n).astype(float),
        "home_home_win_rate_l5": rng.uniform(0, 1, n),
        "away_away_win_rate_l5": rng.uniform(0, 1, n),
        "h2h_home_win_rate_n": rng.uniform(0, 1, n),
        "home_elo": home_elo,
        "away_elo": away_elo,
        "home_draw_rate_l5": rng.uniform(0, 1, n),
        "away_draw_rate_l5": rng.uniform(0, 1, n),
        "home_home_draw_rate_l5": rng.uniform(0, 1, n),
        "away_away_draw_rate_l5": rng.uniform(0, 1, n),
        "h2h_draw_rate_n": rng.uniform(0, 1, n),
        "elo_abs_diff": np.abs(home_elo - away_elo),
        "ppg_diff_l5": (home_points - away_points) / 5.0,
        "gf_diff_l5": rng.uniform(-3, 3, n),
        "ga_diff_l5": rng.uniform(-3, 3, n),
        "recent_total_goals_avg_l5": rng.uniform(0.5, 5, n),
    }
    frame = pd.DataFrame(data)[list(FEATURE_COLUMNS)]
    # No prior meeting: both head-to-head rates are missing together, as in match_features.
    no_h2h = rng.random(n) < 0.15
    frame.loc[no_h2h, ["h2h_home_win_rate_n", "h2h_draw_rate_n"]] = np.nan
    # A few other gaps so the median-imputer branch is exercised too.
    frame.loc[rng.random(n) < 0.03, "home_goals_scored_avg_l5"] = np.nan
    frame.loc[rng.random(n) < 0.03, "away_elo"] = np.nan
    strength = (home_elo - away_elo) / 120 + (home_points - away_points) / 10 + 0.25
    noise = rng.logistic(size=n)
    frame["result_code"] = np.select([strength + noise > 0.9, strength + noise < -0.6], [2, 0], default=1)
    return frame


def to_request_row(row: pd.Series, features) -> dict:
    return {name: (None if math.isnan(float(row[name])) else float(row[name])) for name in features}


@pytest.fixture(scope="session")
def train_frame() -> pd.DataFrame:
    return make_frame(1500, seed=1)


@pytest.fixture(scope="session")
def score_frame() -> pd.DataFrame:
    return make_frame(400, seed=2)


@pytest.fixture(scope="session")
def fitted_logreg(train_frame):
    from football_pipeline.models import feature_matrix, logreg_pipeline, target_vector

    pipe = logreg_pipeline()
    pipe.fit(feature_matrix(train_frame), target_vector(train_frame))
    return pipe


SYNTHETIC_METADATA = {
    "competition": "E0",
    "algorithm": "logistic_regression",
    "model_run_id": 0,
    "feature_version": "test",
    "trained_through": None,
    "source_artifact": "synthetic",
}


@pytest.fixture(scope="session")
def exported_doc(fitted_logreg) -> dict:
    import export_model

    return export_model.build_document(fitted_logreg, dict(SYNTHETIC_METADATA))


@pytest.fixture
def model_file(tmp_path, exported_doc) -> Path:
    import export_model

    path = tmp_path / "model.json"
    path.write_text(export_model.dumps(exported_doc), encoding="utf-8")
    return path


@pytest.fixture
def handler(model_file, monkeypatch):
    """A freshly imported handler module whose init loaded ``model_file``."""
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    sys.modules.pop("football_inference.handler", None)
    import football_inference.handler as module

    yield module
    sys.modules.pop("football_inference.handler", None)
