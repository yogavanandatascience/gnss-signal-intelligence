from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.inference import (
    predict_ml,
    predict_dl,
    feature_columns
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

CLASSES = {
    "Jamming",
    "Spoofing",
    "Meaconing",
    "Jamming+Spoofing"
}


def test_ml_prediction():

    df = pd.read_csv(DATA / "ml_features.csv")

    features = {
        column: float(df.iloc[0][column])
        for column in feature_columns
    }

    result = predict_ml(features)

    assert result["prediction"] in CLASSES
    assert 0 <= result["confidence"] <= 1

    assert np.isclose(
        sum(result["probabilities"].values()),
        1.0,
        atol=1e-5
    )


def test_dl_prediction():

    sequences = np.load(
        DATA / "dl_sequences.npy"
    )

    result = predict_dl(sequences[0])

    assert result["prediction"] in CLASSES
    assert 0 <= result["confidence"] <= 1

    assert np.isclose(
        sum(result["probabilities"].values()),
        1.0,
        atol=1e-5
    )


def test_ml_invalid_input():

    with pytest.raises(ValueError):
        predict_ml({})


def test_dl_invalid_shape():

    with pytest.raises(ValueError):
        predict_dl([[1, 2, 3]])


def test_dl_invalid_values():

    invalid = np.full((30, 19), np.nan)

    with pytest.raises(ValueError):
        predict_dl(invalid)
