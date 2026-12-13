
from pathlib import Path
import json
import numpy as np
import pandas as pd


RF_FEATURES = [
    "agcCnt_01", "agcCnt_02",
    "noisePerMS_01", "noisePerMS_02",
    "magI_01", "magI_02",
    "magQ_01", "magQ_02",
    "ofsI_01", "ofsI_02",
    "ofsQ_01", "ofsQ_02"
]

PVT_FEATURES = [
    "fixType", "numSV",
    "hAcc", "vAcc",
    "pDOP", "sAcc", "tAcc"
]

RECEIVER_INDICATORS = [
    "jamInd_01", "jamInd_02",
    "jammingState_01", "jammingState_02"
]


def prepare_table(df, time_column, features):

    df = df[["time"] + features].copy() if time_column == "time" else \
        df[[time_column] + features].copy()

    df = df.rename(columns={time_column: "time"})

    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce",
        format="mixed"
    )

    for col in features:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.replace([np.inf, -np.inf], np.nan)

    df = (
        df.dropna(subset=["time"])
        .sort_values("time")
        .drop_duplicates("time")
        .reset_index(drop=True)
    )

    return df


def load_recording(directory, raw_path):

    relative_path = directory.relative_to(raw_path)

    with open(directory / "scenario.json") as file:
        metadata = json.load(file)

    rf = pd.read_csv(directory / "mon_rf.csv")

    pvt = pd.read_csv(directory / "nav_pvt.csv")

    rf = prepare_table(
        rf,
        "real_time",
        RF_FEATURES + RECEIVER_INDICATORS
    )

    pvt = prepare_table(
        pvt,
        "real_time",
        PVT_FEATURES
    )

    merged = pd.merge_asof(
        rf,
        pvt,
        on="time",
        direction="backward",
        tolerance=pd.Timedelta(seconds=1)
    )

    merged["recording_id"] = relative_path.as_posix()

    merged["scenario_id"] = str(
        metadata["scenario_id"]
    )

    merged["group_id"] = (
        str(metadata["date"]) + "_" +
        str(metadata["scenario_id"])
    )

    merged["label"] = relative_path.parts[0]

    merged["rover_state"] = relative_path.parts[1]

    return merged


def ingest_dataset(raw_path):

    raw_path = Path(raw_path)

    files = sorted(raw_path.rglob("mon_rf.csv"))

    if not files:
        raise FileNotFoundError(
            "No RF monitoring recordings found."
        )

    recordings = []

    for file in files:

        recording = load_recording(
            file.parent,
            raw_path
        )

        recordings.append(recording)

        print(
            f"Loaded {recording['scenario_id'].iloc[0]}: "
            f"{len(recording)} observations"
        )

    return pd.concat(
        recordings,
        ignore_index=True
    )
