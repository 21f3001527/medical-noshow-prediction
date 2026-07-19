from pydantic import BaseModel, Field
from typing import Literal


class PatientRequest(BaseModel):
    Gender: Literal["F", "M"]
    Age: int = Field(ge=0, le=120, description="Patient age in years")
    Scholarship: Literal[0, 1]
    Hipertension: Literal[0, 1]
    Diabetes: Literal[0, 1]
    Alcoholism: Literal[0, 1]
    Handcap: Literal["0", "1", "2+"]
    SMS_received: Literal[0, 1]
    SchedulingGap: int = Field(ge=0, description="Days between scheduling and appointment")
    ChronicConditionCount: int = Field(ge=0, le=3)
    AppointmentWeekday: Literal[
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]
    AppointmentMonth: Literal[
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]
    ScheduledHour: int = Field(ge=0, le=23)
    AgeGroup: Literal["Child", "Teen", "Young Adult", "Adult", "Senior"]
    NeighbourhoodFreqEncoded: float = Field(ge=0, le=1)
    SmsGapInteraction: int

    class Config:
        json_schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    prediction: int
    probability_no_show: float
    probability_show: float