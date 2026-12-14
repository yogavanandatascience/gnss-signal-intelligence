from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"


@pytest.fixture
def features():
    return pd.read_csv(DATA / "ml_features.csv")


@pytest.fixture
def metadata():
    return pd.read_csv(DATA / "window_metadata.csv")


def test_processed_files_exist():

    files = [
        "fused_gnss.parquet",
        "ml_features.csv",
        "dl_sequences.npy",
        "window_metadata.csv",
        "recording_manifest.csv",
        "attack_events.csv",
        "split_indices.npz"
    ]

    for filename in files:
        assert (DATA / filename).exists()


def test_observations():

    df = pd.read_parquet(
        DATA / "fused_gnss.parquet"
    )

    assert len(df) > 0
    assert df["recording_id"].nunique() == 24

    assert not df.duplicated(
        ["recording_id", "time"]
    ).any()


def test_feature_dimensions(features):

    assert features.shape == (1430, 197)


def test_unique_window_ids(features):

    assert features["window_id"].is_unique


def test_feature_values(features):

    numeric = features.select_dtypes(
        include="number"
    )

    assert np.isfinite(numeric.to_numpy()).all()


def test_dl_dimensions():

    sequences = np.load(
        DATA / "dl_sequences.npy"
    )

    assert sequences.shape == (1430, 30, 19)
    assert np.isfinite(sequences).all()


def test_class_labels(features):

    expected = {
        "Jamming",
        "Spoofing",
        "Meaconing",
        "Jamming+Spoofing"
    }

    assert set(features["label"]) == expected


def test_window_alignment(features, metadata):

    assert np.array_equal(
        features["window_id"].to_numpy(),
        metadata["window_id"].to_numpy()
    )

    assert np.array_equal(
        features["label"].to_numpy(),
        metadata["label"].to_numpy()
    )


def test_no_scenario_leakage(features):

    splits = np.load(DATA / "split_indices.npz")

    train = set(
        features.iloc[splits["train_idx"]]["group_id"]
    )

    val = set(
        features.iloc[splits["val_idx"]]["group_id"]
    )

    test = set(
        features.iloc[splits["test_idx"]]["group_id"]
    )

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)


def test_split_coverage(features):

    splits = np.load(DATA / "split_indices.npz")

    indices = np.concatenate([
        splits["train_idx"],
        splits["val_idx"],
        splits["test_idx"]
    ])

    assert len(indices) == len(features)
    assert np.array_equal(
        np.sort(indices),
        np.arange(len(features))
    )

    for name in ["train_idx", "val_idx", "test_idx"]:

        subset = features.iloc[splits[name]]

        assert subset["label"].nunique() == 4
