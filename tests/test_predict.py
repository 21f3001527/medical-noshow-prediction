from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


VALID_PATIENT_PAYLOAD = {
    "Gender": "F",
    "Age": 45,
    "Scholarship": 0,
    "Hipertension": 1,
    "Diabetes": 0,
    "Alcoholism": 0,
    "Handcap": "0",
    "SMS_received": 1,
    "SchedulingGap": 5,
    "ChronicConditionCount": 1,
    "AppointmentWeekday": "Wednesday",
    "AppointmentMonth": "May",
    "ScheduledHour": 10,
    "AgeGroup": "Adult",
    "NeighbourhoodFreqEncoded": 0.035077,
    "SmsGapInteraction": 5
}


def test_predict_valid_input_returns_200():
    """
    Test that a valid patient payload returns HTTP 200.
    """
    response = client.post("/predict", json=VALID_PATIENT_PAYLOAD)

    assert response.status_code == 200


def test_predict_response_structure():
    """
    Test that the prediction response contains all expected fields.
    """
    response = client.post("/predict", json=VALID_PATIENT_PAYLOAD)
    data = response.json()

    assert "prediction" in data
    assert "probability_no_show" in data
    assert "probability_show" in data


def test_predict_prediction_is_binary():
    """
    Test that the prediction value is either 0 or 1.
    """
    response = client.post("/predict", json=VALID_PATIENT_PAYLOAD)
    data = response.json()

    assert data["prediction"] in [0, 1]


def test_predict_probabilities_are_valid_range():
    """
    Test that both probabilities fall within the valid [0, 1] range.
    """
    response = client.post("/predict", json=VALID_PATIENT_PAYLOAD)
    data = response.json()

    assert 0.0 <= data["probability_no_show"] <= 1.0
    assert 0.0 <= data["probability_show"] <= 1.0


def test_predict_probabilities_sum_to_one():
    """
    Test that probability_show and probability_no_show sum to approximately 1.
    """
    response = client.post("/predict", json=VALID_PATIENT_PAYLOAD)
    data = response.json()

    total = data["probability_show"] + data["probability_no_show"]

    assert abs(total - 1.0) < 1e-6


def test_predict_missing_field_returns_422():
    """
    Test that a payload missing a required field returns HTTP 422.
    """
    incomplete_payload = VALID_PATIENT_PAYLOAD.copy()
    del incomplete_payload["Age"]

    response = client.post("/predict", json=incomplete_payload)

    assert response.status_code == 422


def test_predict_invalid_gender_returns_422():
    """
    Test that an invalid Gender value is rejected.
    """
    invalid_payload = VALID_PATIENT_PAYLOAD.copy()
    invalid_payload["Gender"] = "X"

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_predict_invalid_scholarship_value_returns_422():
    """
    Test that a non-binary Scholarship value is rejected.
    """
    invalid_payload = VALID_PATIENT_PAYLOAD.copy()
    invalid_payload["Scholarship"] = 10

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_predict_negative_age_returns_422():
    """
    Test that a negative Age value is rejected.
    """
    invalid_payload = VALID_PATIENT_PAYLOAD.copy()
    invalid_payload["Age"] = -5

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_predict_boundary_age_values():
    """
    Test that boundary Age values (0 and 120) are accepted.
    """
    payload_young = VALID_PATIENT_PAYLOAD.copy()
    payload_young["Age"] = 0

    payload_old = VALID_PATIENT_PAYLOAD.copy()
    payload_old["Age"] = 120

    response_young = client.post("/predict", json=payload_young)
    response_old = client.post("/predict", json=payload_old)

    assert response_young.status_code == 200
    assert response_old.status_code == 200


def test_predict_invalid_appointment_weekday_returns_422():
    """
    Test that an invalid AppointmentWeekday value is rejected.
    """
    invalid_payload = VALID_PATIENT_PAYLOAD.copy()
    invalid_payload["AppointmentWeekday"] = "Funday"

    response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422