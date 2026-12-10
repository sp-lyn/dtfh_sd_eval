import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# The CLI modules live at the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from io_processing import prepare_data


def make_frame(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 90, size=n)
    return pd.DataFrame(
        {
            "age": age,
            "weight": rng.normal(75, 12, size=n).round(1),
            "systolic": (100 + 0.4 * age + rng.normal(0, 8, size=n)).round(0),
            "hdl": rng.normal(1.4, 0.3, size=n).round(2),
            "sex": rng.choice(["F", "M"], size=n),
            "smoker": rng.choice(["never", "former", "current"], size=n),
        }
    )


@pytest.fixture(scope="session")
def raw_frames():
    return make_frame(300, seed=1), make_frame(400, seed=2)


@pytest.fixture(scope="session")
def prepared_frames(raw_frames):
    real, syn = raw_frames
    return prepare_data(real, syn, n_samples=200, n_features=6)


@pytest.fixture
def csv_files(tmp_path, raw_frames):
    real, syn = raw_frames
    real_path, syn_path = tmp_path / "real.csv", tmp_path / "synthetic.csv"
    real.to_csv(real_path, index=False)
    syn.to_csv(syn_path, index=False)
    return real_path, syn_path
