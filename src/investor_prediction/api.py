"""FastAPI service that scores a session and returns the predicted outcome.

Run locally:
    uvicorn investor_prediction.api:app --reload
"""

import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import DEFAULT_MODEL_PATH, TARGET_LABELS

MODEL_PATH = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["model"] = joblib.load(MODEL_PATH)
    yield
    _state.clear()


app = FastAPI(
    title="Investor Prediction API",
    description="Predicts whether a website session belongs to an investor, "
    "a non-investor, or a potential investor who may drop out.",
    lifespan=lifespan,
)


class Session(BaseModel):
    browser: str = Field(examples=["Chrome"])
    device_type: str = Field(examples=["Desktop"])
    os: str = Field(examples=["Windows"])
    path1: str = Field(examples=["investor"])
    path2: str = Field(examples=["opportunity"])
    path3: str = Field(examples=["list"])
    event_type: str = Field(examples=["click"])
    day_name: str = Field(examples=["Tuesday"])
    day_parts: str = Field(examples=["Evening"])
    week_label: str = Field(examples=["Weekday"])
    duration_minutes: float = Field(ge=0, examples=[19.5])
    total_pages: int = Field(ge=0, examples=[80])
    number_of_pages: int = Field(ge=0, examples=[3])


class Prediction(BaseModel):
    invest: str
    probabilities: dict


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_PATH}


@app.post("/predict", response_model=Prediction)
def predict(session: Session) -> Prediction:
    model = _state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    row = pd.DataFrame([session.model_dump()])
    proba = model.predict_proba(row)[0]
    label = TARGET_LABELS[int(proba.argmax())]
    return Prediction(
        invest=label,
        probabilities={TARGET_LABELS[i]: round(float(p), 4) for i, p in enumerate(proba)},
    )
