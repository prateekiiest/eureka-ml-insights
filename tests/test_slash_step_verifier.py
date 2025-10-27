import pandas as pd

from eureka_ml_insights.data_utils.transform import SlashStepVerifierTransform


def test_slash_step_verifier_correct_on_first_step():
    df = pd.DataFrame([
        {
            "model_output": "right / down / left",
            "ground_truth": "right",
            "is_valid": True,
        }
    ])

    t = SlashStepVerifierTransform()
    out = t.transform(df.copy())

    assert out.loc[0, "verification_result"] == "correct"
    trace = out.loc[0, "verification_trace"]
    assert isinstance(trace, list) and len(trace) >= 1
    assert trace[0]["result"] == "correct"


def test_slash_step_verifier_incorrect_when_no_match():
    df = pd.DataFrame([
        {
            "model_output": "up / up / up",
            "ground_truth": "right",
            "is_valid": True,
        }
    ])

    t = SlashStepVerifierTransform()
    out = t.transform(df.copy())

    assert out.loc[0, "verification_result"] == "incorrect"
    trace = out.loc[0, "verification_trace"]
    assert all(step["result"] == "incorrect" for step in trace)
