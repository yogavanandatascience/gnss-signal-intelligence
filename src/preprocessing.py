
from pathlib import Path
import pandas as pd

from src.ingestion import load_recording
from src.rinex_processing import fuse_rinex


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"


def run_preprocessing():

    PROCESSED_DATA.mkdir(
        parents=True,
        exist_ok=True
    )

    recordings = []

    files = sorted(RAW_DATA.rglob("mon_rf.csv"))

    if not files:
        raise FileNotFoundError(
            "GNSS receiver recordings not found."
        )

    for index, file in enumerate(files, start=1):

        directory = file.parent

        recording = load_recording(
            directory,
            RAW_DATA
        )

        original_rows = len(recording)

        recording = fuse_rinex(
            recording,
            directory / "rinex.csv"
        )

        assert len(recording) == original_rows

        recordings.append(recording)

        print(
            f"[{index}/{len(files)}] "
            f"Processed {directory.name}: "
            f"{len(recording)} rows"
        )

    dataset = pd.concat(
        recordings,
        ignore_index=True
    )

    output = PROCESSED_DATA / "fused_gnss.parquet"

    dataset.to_parquet(
        output,
        index=False
    )

    print("\nPreprocessing completed.")
    print("Final shape:", dataset.shape)
    print("Recording count:",
          dataset["recording_id"].nunique())
    print("Scenario groups:",
          dataset["group_id"].nunique())

    print("\nClass distribution:")
    print(dataset["label"].value_counts())

    print("\nMissing values (%):")
    print(
        (dataset.isna().mean() * 100)
        .sort_values(ascending=False)
        .round(2)
        .to_string()
    )

    print("\nDataset saved:", output)

    return dataset


if __name__ == "__main__":
    run_preprocessing()
