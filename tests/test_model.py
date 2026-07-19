import pytest

from app.predict import predict_patient


VALID_PATIENT_DATA = {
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


def test_longer_scheduling_gap_increases_noshow_risk():
    """
    A patient with a long scheduling gap should have a higher no-show
    probability than an otherwise identical patient with a same-day
    appointment, consistent with the EDA finding that longer gaps
    strongly correlate with no-shows.
    """
    same_day = VALID_PATIENT_DATA.copy()
    same_day["SchedulingGap"] = 0
    same_day["SmsGapInteraction"] = 0

    long_gap = VALID_PATIENT_DATA.copy()
    long_gap["SchedulingGap"] = 60
    long_gap["SmsGapInteraction"] = 0

    result_same_day = predict_patient(same_day)
    result_long_gap = predict_patient(long_gap)

    assert result_long_gap["probability_no_show"] > result_same_day["probability_no_show"]


def test_prediction_is_deterministic():
    """
    The same input should always produce the same output. This catches
    bugs related to model statefulness, random seeds, or data leakage
    between requests.
    """
    result1 = predict_patient(VALID_PATIENT_DATA)
    result2 = predict_patient(VALID_PATIENT_DATA)

    assert result1 == result2


def test_predicted_label_matches_probability_threshold():
    """
    The binary prediction should be consistent with the 0.5 probability
    threshold — if probability_no_show >= 0.5, prediction must be 1,
    and vice versa. Catches bugs where the label and probability are
    computed from different, out-of-sync logic.
    """
    result = predict_patient(VALID_PATIENT_DATA)

    if result["probability_no_show"] >= 0.5:
        assert result["prediction"] == 1
    else:
        assert result["prediction"] == 0


def test_missing_field_raises_runtime_error():
    """
    predict_patient should raise a RuntimeError (not silently produce a
    wrong prediction or crash with an unrelated exception) when a
    required field is missing.
    """
    incomplete_data = VALID_PATIENT_DATA.copy()
    del incomplete_data["Age"]

    with pytest.raises(RuntimeError):
        predict_patient(incomplete_data)


def test_chronic_conditions_do_not_dominate_prediction():
    """
    Based on EDA, chronic conditions (Hipertension, Diabetes, Alcoholism)
    individually showed weak correlation with no-show. This test ensures
    toggling all three doesn't cause an extreme, disproportionate swing
    in predicted probability, which would suggest the model is over-
    relying on a weak signal (a red flag for overfitting on this feature).
    """
    no_conditions = VALID_PATIENT_DATA.copy()
    no_conditions["Hipertension"] = 0
    no_conditions["Diabetes"] = 0
    no_conditions["Alcoholism"] = 0
    no_conditions["ChronicConditionCount"] = 0

    all_conditions = VALID_PATIENT_DATA.copy()
    all_conditions["Hipertension"] = 1
    all_conditions["Diabetes"] = 1
    all_conditions["Alcoholism"] = 1
    all_conditions["ChronicConditionCount"] = 3

    result_none = predict_patient(no_conditions)
    result_all = predict_patient(all_conditions)

    difference = abs(result_all["probability_no_show"] - result_none["probability_no_show"])

    assert difference < 0.3