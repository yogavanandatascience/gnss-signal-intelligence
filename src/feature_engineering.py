
from pathlib import Path
import numpy as np
import pandas as pd

from src.ingestion import (
    RF_FEATURES,
    PVT_FEATURES,
    RECEIVER_INDICATORS
)
from src.signal_processing import (
    extract_signal_features
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"

WINDOW_SIZE = 30
SAMPLING_RATE = 1.0

FEATURE_COLUMNS = RF_FEATURES + PVT_FEATURES


def create_windows(dataset):

    sequences = []
    engineered_features = []
    window_metadata = []

    for recording_id, recording in dataset.groupby(
        "recording_id"
    ):

        recording = recording.sort_values(
            "time"
        ).reset_index(drop=True)

        time = pd.to_datetime(recording["time"])

        intervals = time.diff().dt.total_seconds()

        # Start a new segment when there is a gap
        # or an unexpected sampling interval.
        segment_ids = (
            ~intervals.between(0.8, 1.2)
        ).cumsum()

        for _, segment in recording.groupby(
            segment_ids
        ):

            for start in range(
                0,
                len(segment) - WINDOW_SIZE + 1,
                WINDOW_SIZE
            ):

                window = segment.iloc[
                    start:start + WINDOW_SIZE
                ]

                numeric = window[
                    FEATURE_COLUMNS
                ].copy()

                # Reject windows with excessive missing data.
                if (numeric.isna().mean() > 0.1).any():
                    continue

                # Impute only within this window.
                numeric = numeric.fillna(
                    numeric.median()
                )

                array = numeric.to_numpy(
                    dtype=np.float32
                )

                if not np.isfinite(array).all():
                    continue

                first = window.iloc[0]

                metadata = {
                    "window_id": len(sequences),
                    "recording_id": recording_id,
                    "group_id": first["group_id"],
                    "scenario_id": first["scenario_id"],
                    "label": first["label"],
                    "start_time": first["time"],
                    "end_time": window.iloc[-1]["time"]
                }

                feature_row = metadata.copy()

                for column in FEATURE_COLUMNS:

                    features = extract_signal_features(
                        numeric[column].to_numpy(),
                        fs=SAMPLING_RATE
                    )

                    for name, value in features.items():

                        feature_row[
                            f"{column}_{name}"
                        ] = value

                # Keep receiver indicators separately
                # for later baseline comparisons.
                for col in RECEIVER_INDICATORS:

                    metadata[f"{col}_max"] = (
                        window[col].max()
                    )

                sequences.append(array)

                engineered_features.append(
                    feature_row
                )

                window_metadata.append(metadata)

    if not sequences:
        raise ValueError(
            "No valid windows were generated."
        )

    return (
        pd.DataFrame(engineered_features),
        np.stack(sequences),
        pd.DataFrame(window_metadata)
    )


def run_feature_engineering():

    dataset = pd.read_parquet(
        PROCESSED_DATA / "fused_gnss.parquet"
    )

    features, sequences, metadata = create_windows(
        dataset
    )

    features.to_csv(
        PROCESSED_DATA / "ml_features.csv",
        index=False
    )

    np.save(
        PROCESSED_DATA / "dl_sequences.npy",
        sequences
    )

    metadata.to_csv(
        PROCESSED_DATA / "window_metadata.csv",
        index=False
    )

    print("Feature engineering completed.")

    print("\nML dataset shape:", features.shape)

    print("DL tensor shape:", sequences.shape)

    print("Scenario groups:",
          metadata["group_id"].nunique())

    print("\nWindow distribution:")

    print(metadata["label"].value_counts())

    print("\nGroups per class:")

    print(
        metadata.groupby("label")["group_id"]
        .nunique()
    )

    return features, sequences, metadata


if __name__ == "__main__":
    run_feature_engineering()
