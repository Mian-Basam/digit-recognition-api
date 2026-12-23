"""HTTP API for the trained digit classifier. Run train.py first to create model.joblib."""
from functools import lru_cache
from typing import Annotated

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from train import MODEL_PATH

app = FastAPI(title="Digit Recognition API")

Pixel = Annotated[float, Field(ge=0, le=16)]


class DigitImage(BaseModel):
    pixels: list[Pixel] = Field(
        min_length=64, max_length=64, description="An 8x8 image, row by row, from 0 (blank) to 16 (ink)"
    )


@lru_cache
def load_model():
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}


@app.post("/predict")
def predict(image: DigitImage):
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model not trained. Run: python train.py")
    return {"digit": int(load_model().predict([image.pixels])[0])}
