import json
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

sns.set_theme(style="whitegrid")


def evaluate():

    with open(REPORTS / "ml_test_results.json") as f:
        ml = json.load(f)

    with open(REPORTS / "dl_test_results.json") as f:
        dl = json.load(f)

    validation = pd.read_csv(
        REPORTS / "ml_validation_results.csv"
    )

    ml["validation_macro_f1"] = float(
        validation.loc[
            validation["model"] == ml["model"],
            "macro_f1"
        ].iloc[0]
    )

    comparison = pd.DataFrame([ml, dl])

    comparison.to_csv(
        REPORTS / "model_comparison.csv",
        index=False
    )

    print("\nFinal model comparison:")
    print(comparison.to_string(index=False))

    # Model comparison chart
    metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1"
    ]

    ax = comparison.set_index(
        "model"
    )[metrics].plot(
        kind="bar",
        figsize=(10, 6),
        color=["#2563eb", "#0d9488", "#f59e0b"]
    )

    ax.set_ylim(0, 1)
    ax.set_title("GNSS Interference Model Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        REPORTS / "model_comparison.png",
        dpi=200
    )

    plt.close()

    # Confusion matrices
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 6)
    )

    for ax, filename, title in [
        (
            axes[0],
            "ml_confusion_matrix.csv",
            "Gradient Boosting"
        ),
        (
            axes[1],
            "dl_confusion_matrix.csv",
            "1D CNN"
        )
    ]:

        cm = pd.read_csv(
            REPORTS / filename,
            index_col=0
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax
        )

        ax.set_title(title)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")

    plt.tight_layout()

    plt.savefig(
        REPORTS / "confusion_matrices.png",
        dpi=200
    )

    plt.close()

    # CNN learning curves
    history = pd.read_csv(
        REPORTS / "dl_training_history.csv"
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    axes[0].plot(
        history["epoch"],
        history["train_loss"],
        label="Training loss"
    )

    axes[0].plot(
        history["epoch"],
        history["val_loss"],
        label="Validation loss"
    )

    axes[0].set_title("CNN Learning Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        history["epoch"],
        history["val_macro_f1"],
        color="green"
    )

    axes[1].set_title("Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)

    plt.tight_layout()

    plt.savefig(
        REPORTS / "cnn_training_curves.png",
        dpi=200
    )

    plt.close()

    print("\nEvaluation reports generated successfully.")


if __name__ == "__main__":
    evaluate()
