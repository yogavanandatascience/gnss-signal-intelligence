import json
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import JSONB

from src.database import get_engine


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"


def run_etl():

    print("Starting GNSS ETL pipeline...")

    # Extract
    recordings = pd.read_csv(
        DATA / "recording_manifest.csv"
    )

    observations = pd.read_parquet(
        DATA / "fused_gnss.parquet"
    )

    events = pd.read_csv(
        DATA / "attack_events.csv"
    )

    windows = pd.read_csv(
        DATA / "window_metadata.csv"
    )

    features = pd.read_csv(
        DATA / "ml_features.csv"
    )

    print("Extraction completed.")

    # Transform timestamps
    recordings["date"] = pd.to_datetime(
        recordings["date"]
    ).dt.date

    for df in [recordings, windows]:
        for column in ["start_time", "end_time"]:
            df[column] = pd.to_datetime(
                df[column], format="mixed"
            )

    events["event_time_utc"] = pd.to_datetime(
        events["event_time_utc"],
        utc=True,
        format="mixed"
    )

    observations["time"] = pd.to_datetime(
        observations["time"]
    )

    metadata_columns = [
        "window_id",
        "recording_id",
        "group_id",
        "scenario_id",
        "label",
        "start_time",
        "end_time"
    ]

    feature_columns = [
        c for c in features.columns
        if c not in metadata_columns
    ]

    # Convert numeric ML features to JSONB
    feature_values = features[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    ml_records = pd.DataFrame({
        "window_id": features["window_id"],
        "features": json.loads(
            feature_values.to_json(orient="records")
        )
    })

    print("Transformation completed.")
    print("Engineered features:", len(feature_columns))

    expected = {
        "recordings": len(recordings),
        "gnss_observations": len(observations),
        "attack_events": len(events),
        "window_metadata": len(windows),
        "ml_features": len(ml_records)
    }

    engine = get_engine()

    try:
        # One transaction: rolls back on failure
        with engine.begin() as conn:

            # Refresh project data without duplicates
            conn.execute(text("""
                TRUNCATE TABLE
                    ml_features,
                    window_metadata,
                    attack_events,
                    gnss_observations,
                    recordings
                RESTART IDENTITY
            """))

            datasets = [
                ("recordings", recordings),
                ("gnss_observations", observations),
                ("attack_events", events),
                ("window_metadata", windows),
                ("ml_features", ml_records)
            ]

            for table, df in datasets:

                options = {}

                if table == "ml_features":
                    options["dtype"] = {
                        "features": JSONB()
                    }

                df.to_sql(
                    table,
                    conn,
                    if_exists="append",
                    index=False,
                    chunksize=500,
                    **options
                )

                print(
                    f"Loaded {table}: {len(df)} rows"
                )

            # Validate database row counts
            for table, expected_count in expected.items():

                actual = conn.execute(
                    text(f"SELECT COUNT(*) FROM {table}")
                ).scalar_one()

                if actual != expected_count:
                    raise ValueError(
                        f"Row count mismatch: {table}"
                    )

                print(f"Validated {table}: {actual}")

        print("\nETL pipeline completed successfully.")
        print("Total records loaded:", sum(expected.values()))

    finally:
        engine.dispose()


if __name__ == "__main__":
    run_etl()
