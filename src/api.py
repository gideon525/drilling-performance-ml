from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.predict import predict_rop


app = FastAPI(
    title="Drilling ROP Prediction API",
    version="0.1.0",
    description="Educational drilling performance application.",
)


class PredictionRequest(BaseModel):
    inputs: dict[str, Any]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        return predict_rop(request.inputs)
    except ValueError as error:
        # Explain invalid inputs to the caller.
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error