from fastapi import FastAPI, HTTPException

from app.predict import predict_patient
from app.schemas import PatientRequest, PredictionResponse

app = FastAPI(
    title="Medical No-Show Prediction",
    description="Predict whether a patient will miss a scheduled medical appointment.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Medical No-Show Prediction API is running."
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PatientRequest):
    try:
        result = predict_patient(request.model_dump())
        return PredictionResponse(**result)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))