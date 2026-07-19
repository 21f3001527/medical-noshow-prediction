# API Documentation

## Overview
The Medical Appointment No-Show Prediction API is a REST service built with FastAPI. It predicts whether a patient will miss their scheduled medical appointment based on appointment and patient characteristics.

**Base URL (local)**: `http://localhost:8000`

**Interactive docs**: `http://localhost:8000/docs` (Swagger UI)

---

## Endpoints

### `GET /`

Returns a simple status message confirming the API is running.

**Response**
```json
{
  "message": "Medical No-Show Prediction API is running."
}
```

---

### `GET /health`

Lightweight liveness check, used by orchestration tools (e.g., Docker, Kubernetes) to verify the service is responsive.

**Response**
```json
{
  "status": "healthy"
}
```

---

### `POST /predict`

Predicts whether a patient will attend or miss their appointment, given appointment and patient details.

**Request Body**

| Field | Type | Description | Valid Values |
|---|---|---|---|
| `Gender` | string | Patient's gender | `"F"`, `"M"` |
| `Age` | integer | Patient's age | `0`–`120` |
| `Scholarship` | integer | Brazilian welfare program enrollment | `0`, `1` |
| `Hipertension` | integer | Hypertension diagnosis flag | `0`, `1` |
| `Diabetes` | integer | Diabetes diagnosis flag | `0`, `1` |
| `Alcoholism` | integer | Alcoholism flag | `0`, `1` |
| `Handcap` | string | Disability severity level | `"0"`, `"1"`, `"2+"` |
| `SMS_received` | integer | Whether an SMS reminder was sent | `0`, `1` |
| `SchedulingGap` | integer | Days between booking and appointment date | `≥ 0` |
| `ChronicConditionCount` | integer | Count of chronic conditions (Hipertension + Diabetes + Alcoholism) | `0`–`3` |
| `AppointmentWeekday` | string | Day of the week of the appointment | `"Monday"`–`"Sunday"` |
| `AppointmentMonth` | string | Month of the appointment | `"January"`–`"December"` |
| `ScheduledHour` | integer | Hour of day the appointment was booked | `0`–`23` |
| `AgeGroup` | string | Bucketed age category | `"Child"`, `"Teen"`, `"Young Adult"`, `"Adult"`, `"Senior"` |
| `NeighbourhoodFreqEncoded` | float | Frequency-encoded neighbourhood value | `0`–`1` |
| `SmsGapInteraction` | integer | Interaction term (`SMS_received × SchedulingGap`) | — |

**Example Request**
```json
{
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
```

**Example Response**
```json
{
  "prediction": 1,
  "probability_no_show": 0.6452704832375686,
  "probability_show": 0.35472951676243136
}
```

**Response Fields**

| Field | Type | Description |
|---|---|---|
| `prediction` | integer | `0` = patient likely to show up, `1` = patient likely to no-show |
| `probability_no_show` | float | Model confidence that the patient will not show up (0–1) |
| `probability_show` | float | Model confidence that the patient will show up (0–1) |

**Error Responses**

| Status Code | Cause |
|---|---|
| `422 Unprocessable Entity` | Invalid or missing fields in the request body (e.g., `Age: -5`, `Gender: "X"`) |
| `500 Internal Server Error` | Unexpected failure during preprocessing or prediction |

---

## Testing the API

**Using curl:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Gender": "F", "Age": 45, "Scholarship": 0, "Hipertension": 1,
    "Diabetes": 0, "Alcoholism": 0, "Handcap": "0", "SMS_received": 1,
    "SchedulingGap": 5, "ChronicConditionCount": 1,
    "AppointmentWeekday": "Wednesday", "AppointmentMonth": "May",
    "ScheduledHour": 10, "AgeGroup": "Adult",
    "NeighbourhoodFreqEncoded": 0.035077, "SmsGapInteraction": 5
  }'
```

**Using Swagger UI**: Navigate to `/docs`, expand `POST /predict`, click "Try it out", edit the example payload, and click "Execute".