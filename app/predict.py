from pathlib import Path

import joblib
import pandas as pd


# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load artifacts
model = joblib.load(PROJECT_ROOT / "artifacts" / "final_model.pkl")
preprocessor = joblib.load(PROJECT_ROOT / "artifacts" / "preprocessor.pkl")


def predict_patient(patient_data: dict) -> dict:
    """
    Predict whether a patient will attend or miss an appointment.

    Parameters
    ----------
    patient_data : dict
        Raw patient information.

    Returns
    -------
    dict
        Prediction and probabilities.

    Raises
    ------
    RuntimeError
        If preprocessing or prediction fails.
    """
    try:
        # Convert input to DataFrame
        patient_df = pd.DataFrame([patient_data])

        # Ensure Handcap is treated as string
        patient_df["Handcap"] = patient_df["Handcap"].astype(str)

        # Apply preprocessing
        patient_processed = preprocessor.transform(patient_df)

        # Predict
        prediction = model.predict(patient_processed)[0]

        # Predict probabilities
        probability = model.predict_proba(patient_processed)[0]

        return {
            "prediction": int(prediction),
            "probability_no_show": float(probability[1]),
            "probability_show": float(probability[0]),
        }

    except Exception as e:
        raise RuntimeError(f"Prediction failed: {e}") from e