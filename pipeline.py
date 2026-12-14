import subprocess
import sys
import time
import json

from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

STAGES = [
    ("Data preprocessing", "src.preprocessing"),
    ("Feature engineering", "src.feature_engineering"),
    ("PostgreSQL ETL", "src.etl"),
    ("Machine learning", "src.train_ml"),
    ("Deep learning", "src.train_dl"),
    ("Model evaluation", "src.evaluation")
]


def run_pipeline():

    started = time.perf_counter()
    results = []

    print("=" * 60)
    print("GNSS SIGNAL INTELLIGENCE PIPELINE")
    print("=" * 60)

    try:

        for number, (name, module) in enumerate(
            STAGES, start=1
        ):

            print(
                f"\n[{number}/{len(STAGES)}] {name}",
                flush=True
            )

            stage_start = time.perf_counter()

            result = subprocess.run(
                [sys.executable, "-m", module],
                cwd=ROOT
            )

            duration = round(
                time.perf_counter() - stage_start, 2
            )

            results.append({
                "stage": name,
                "duration_seconds": duration,
                "status": (
                    "success"
                    if result.returncode == 0
                    else "failed"
                )
            })

            if result.returncode != 0:
                raise RuntimeError(
                    f"Pipeline failed at {name}"
                )

            print(f"Completed in {duration} seconds")

        print("\nRunning automated validation tests...")
        subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-v"],
            cwd=ROOT,
            check=True
        )

        print("\nPIPELINE COMPLETED SUCCESSFULLY")

    finally:

        report = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "duration_seconds": round(
                time.perf_counter() - started, 2
            ),
            "stages": results
        }

        with open(
            REPORTS / "pipeline_run.json", "w"
        ) as f:
            json.dump(report, f, indent=4)

        print("\nPipeline execution report saved.")


if __name__ == "__main__":
    run_pipeline()
