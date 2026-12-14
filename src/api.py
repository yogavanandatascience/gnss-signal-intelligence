from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.inference import (
    predict_ml,
    predict_dl,
    feature_columns
)

app = FastAPI(
    title="GNSS Signal Intelligence API",
    description=(
        "Experimental GNSS interference "
        "scenario classification using ML and DL"
    ),
    version="1.0.0"
)


class MLRequest(BaseModel):
    features: dict[str, float]


class DLRequest(BaseModel):
    sequence: list[list[float]]


@app.get("/")
def root():

    return {
        "project": "GNSS Signal Intelligence",
        "status": "running",
        "models": [
            "Gradient Boosting",
            "1D CNN"
        ]
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "models_loaded": True
    }


@app.get("/features")
def features():

    return {
        "feature_count": len(feature_columns),
        "features": feature_columns
    }


@app.post("/predict/ml")
def ml_prediction(request: MLRequest):

    try:
        return predict_ml(request.features)

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )


@app.post("/predict/dl")
def dl_prediction(request: DLRequest):

    try:
        return predict_dl(request.sequence)

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )
