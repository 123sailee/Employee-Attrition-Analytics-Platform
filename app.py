import os
import time
import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import Dict, Any

app = FastAPI(
    title="Employee Attrition Prediction API",
    description="Enterprise REST API serving the winning Linear Discriminant Analysis (LDA) model.",
    version="1.0.0"
)

artifact = joblib.load("attrition_model.pkl")
pipeline = artifact["pipeline"]
feature_cols = artifact["feature_columns"]
cat_cols = artifact["categorical_columns"]
num_cols = artifact["numeric_columns"]

ref_df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
DEFAULT_VALUES = {col: float(ref_df[col].median()) for col in num_cols}
DEFAULT_VALUES.update({col: str(ref_df[col].mode()[0]) for col in cat_cols})

API_KEY = os.getenv("ATTRITION_API_KEY", "hr-attrition-secret-2026")
METRICS = {"total_requests": 0, "avg_latency_ms": 0.0, "high_risk_flagged": 0}

def verify_api_key(x_api_key: str = Header(..., description="API key for authentication")):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid X-API-Key")

class EmployeeRecord(BaseModel):
    features: Dict[str, Any] = Field(
        ...,
        json_schema_extra={
            "example": {
                "Age": 29, "Department": "Sales", "JobRole": "Sales Representative",
                "MonthlyIncome": 3200, "OverTime": "Yes", "EnvironmentSatisfaction": 1,
                "JobSatisfaction": 2, "DistanceFromHome": 18, "TotalWorkingYears": 3
            }
        }
    )

@app.get("/health")
def health_check():
    return {"status": "healthy", "model": artifact["model_name"], "metrics": artifact["metrics"]}

@app.get("/metrics")
def get_metrics():
    return METRICS

@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict_single(record: EmployeeRecord):
    start = time.perf_counter()
    row = DEFAULT_VALUES.copy()
    for k, v in record.features.items():
        if k in row:
            row[k] = v

    input_df = pd.DataFrame([row])[feature_cols]
    prob = float(pipeline.predict_proba(input_df)[0][1])
    risk = "High" if prob >= 0.60 else ("Medium" if prob >= 0.30 else "Low")

    latency_ms = (time.perf_counter() - start) * 1000
    n = METRICS["total_requests"]
    METRICS["avg_latency_ms"] = round(((METRICS["avg_latency_ms"] * n) + latency_ms) / (n + 1), 2)
    METRICS["total_requests"] += 1
    if risk == "High":
        METRICS["high_risk_flagged"] += 1

    return {
        "model_used": artifact["model_name"],
        "attrition_probability": round(prob, 4),
        "prediction": "Yes" if prob >= 0.50 else "No",
        "risk_category": risk,
        "latency_ms": round(latency_ms, 2)
    }
