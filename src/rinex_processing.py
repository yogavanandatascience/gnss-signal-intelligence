
import numpy as np
import pandas as pd


RINEX_FEATURES = [
    "observed_satellites",
    "snr_L1_mean",
    "snr_L1_std",
    "snr_L1_min",
    "snr_L2_mean",
    "snr_L2_std",
    "doppler_L1_std",
    "doppler_L2_std",
    "snr_L2_coverage"
]


def aggregate_rinex(file_path):

    df = pd.read_csv(
        file_path,
        usecols=[
            "time", "satellite",
            "snr_L1", "snr_L2",
            "doppler_L1", "doppler_L2"
        ]
    )

    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce",
        format="mixed"
    )

    df = df.dropna(subset=["time"])

    numeric_columns = [
        "snr_L1", "snr_L2",
        "doppler_L1", "doppler_L2"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.replace([np.inf, -np.inf], np.nan)

    # Aggregate into one-second measurement intervals.
    # Label each interval by its ending time.
    df["time"] = (
        df["time"].dt.floor("s")
        + pd.Timedelta(seconds=1)
    )

    aggregated = (
        df.groupby("time")
        .agg(
            observed_satellites=("satellite", "nunique"),
            snr_L1_mean=("snr_L1", "mean"),
            snr_L1_std=("snr_L1", "std"),
            snr_L1_min=("snr_L1", "min"),
            snr_L2_mean=("snr_L2", "mean"),
            snr_L2_std=("snr_L2", "std"),
            doppler_L1_std=("doppler_L1", "std"),
            doppler_L2_std=("doppler_L2", "std"),
            snr_L2_coverage=(
                "snr_L2",
                lambda x: x.notna().mean()
            )
        )
        .reset_index()
        .sort_values("time")
    )

    return aggregated


def fuse_rinex(recording, rinex_path):

    aggregated = aggregate_rinex(rinex_path)

    fused = pd.merge_asof(
        recording.sort_values("time"),
        aggregated,
        on="time",
        direction="backward",
        tolerance=pd.Timedelta(seconds=2)
    )

    return fused
