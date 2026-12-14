from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.train_dl import GNSSCNN

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

ml_artifact = joblib.load(
    MODELS / "best_ml_model.joblib"
)

ml_model = ml_artifact["model"]
feature_columns = ml_artifact["feature_columns"]

checkpoint = torch.load(
    MODELS / "gnss_cnn.pt",
    map_location="cpu",
    weights_only=True
)

dl_model = GNSSCNN(
    checkpoint["channels"],
    len(checkpoint["classes"])
)

dl_model.load_state_dict(
    checkpoint["model_state_dict"]
)

dl_model.eval()


def predict_ml(features):

    missing = [
        c for c in feature_columns
        if c not in features
    ]

    if missing:
        raise ValueError(
            f"Missing {len(missing)} required features"
        )

    X = pd.DataFrame(
        [features],
        columns=feature_columns
    )

    X = X.replace([np.inf, -np.inf], np.nan)

    probabilities = ml_model.predict_proba(X)[0]

    classes = ml_model.classes_

    index = int(np.argmax(probabilities))

    return {
        "model": ml_artifact["model_name"],
        "prediction": str(classes[index]),
        "confidence": float(probabilities[index]),
        "probabilities": {
            str(label): float(prob)
            for label, prob in zip(
                classes, probabilities
            )
        }
    }


def predict_dl(sequence):

    X = np.asarray(sequence, dtype=np.float32)

    expected_shape = (
        30, checkpoint["channels"]
    )

    if X.shape != expected_shape:
        raise ValueError(
            f"Expected input shape {expected_shape}"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Sequence contains invalid values"
        )

    mean = np.array(
        checkpoint["mean"], dtype=np.float32
    )

    std = np.array(
        checkpoint["std"], dtype=np.float32
    )

    X = (X - mean) / std

    X = torch.from_numpy(
        X.T.copy()
    ).unsqueeze(0)

    with torch.no_grad():

        probabilities = torch.softmax(
            dl_model(X), dim=1
        )[0].numpy()

    classes = checkpoint["classes"]

    index = int(np.argmax(probabilities))

    return {
        "model": "1d_cnn",
        "prediction": classes[index],
        "confidence": float(probabilities[index]),
        "probabilities": {
            label: float(prob)
            for label, prob in zip(
                classes, probabilities
            )
        }
    }
