"""FastAPI service that scores 10-year CHD risk.

Usage:
    uvicorn predict:app --host 0.0.0.0 --port 9696
"""

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

from features import add_features

MODEL_PATH = Path(__file__).resolve().parent / "models" / "model.bin"

bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
threshold = bundle["threshold"]
model_name = bundle["model_name"]

app = FastAPI(title="10-Year CHD Risk Prediction")


class PatientData(BaseModel):
    """One patient. Fields that can be missing in the training data are optional."""

    # Reject unknown keys: a misspelt optional field would otherwise be imputed silently
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "male": 1,
                    "age": 54,
                    "education": 2,
                    "current_smoker": 1,
                    "cigs_per_day": 15,
                    "bp_meds": 0,
                    "prevalent_stroke": 0,
                    "prevalent_hyp": 1,
                    "diabetes": 1,
                    "tot_chol": 240,
                    "sys_bp": 148,
                    "dia_bp": 92,
                    "bmi": 22.6,
                    "heart_rate": 78,
                    "glucose": 135,
                }
            ]
        },
    )

    male: Literal[0, 1] = Field(description="Sex: 1 = male, 0 = female")
    age: int = Field(ge=18, le=100, description="Age in years (training data: 32-70)")
    education: Literal[1, 2, 3, 4] | None = Field(
        default=None, description="Education level, 1 (lowest) to 4 (highest)"
    )
    current_smoker: Literal[0, 1] = Field(description="Currently smokes")
    cigs_per_day: float | None = Field(
        default=None, ge=0, le=100, description="Average cigarettes per day"
    )
    bp_meds: Literal[0, 1] | None = Field(
        default=None, description="Takes blood pressure medication"
    )
    prevalent_stroke: Literal[0, 1] = Field(description="Has had a stroke")
    prevalent_hyp: Literal[0, 1] = Field(description="Has hypertension")
    diabetes: Literal[0, 1] = Field(description="Has diabetes")
    tot_chol: float | None = Field(
        default=None, ge=50, le=800, description="Total cholesterol, mg/dL"
    )
    sys_bp: float = Field(ge=60, le=300, description="Systolic pressure, mmHg")
    dia_bp: float = Field(ge=30, le=200, description="Diastolic pressure, mmHg")
    bmi: float | None = Field(
        default=None, ge=10, le=80, description="Body mass index, kg/m2"
    )
    heart_rate: float | None = Field(
        default=None, ge=30, le=220, description="Heart rate, beats per minute"
    )
    glucose: float | None = Field(
        default=None, ge=20, le=600, description="Glucose, mg/dL"
    )

    @model_validator(mode="after")
    def check_blood_pressure(self):
        if self.sys_bp <= self.dia_bp:
            raise ValueError("sys_bp must be greater than dia_bp")
        return self


class Prediction(BaseModel):
    chd_probability: float
    risk_level: Literal["low", "high"]
    threshold: float


@app.get("/health")
def health():
    return {"status": "ok", "model": model_name}


@app.post("/predict")
def predict(patient: PatientData) -> Prediction:
    # astype(float) turns omitted (None) values into NaN for the imputers
    df = pd.DataFrame([patient.model_dump()]).astype(float)
    probability = float(pipeline.predict_proba(add_features(df))[0, 1])
    return Prediction(
        chd_probability=round(probability, 3),
        risk_level="high" if probability >= threshold else "low",
        threshold=threshold,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9696)
