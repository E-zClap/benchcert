import pandas as pd

from benchcert import completion_curve


def test_completion_recommends_probe_that_closes_mixed_fiber():
    data = pd.DataFrame(
        {
            "score_bin": ["high", "high", "high", "high"],
            "prediction": ["yes", "yes", "yes", "yes"],
            "probe_a": ["x", "x", "x", "x"],
            "probe_b": ["safe", "safe", "risky", "risky"],
            "action": ["deploy", "deploy", "hold", "hold"],
        }
    )

    result = completion_curve(
        data,
        evidence_columns=["score_bin", "prediction"],
        action_column="action",
        probe_columns=["probe_a", "probe_b"],
        costs=[1, 1],
    )

    assert result.recommended_probe == "probe_b"
    assert result.summary["recommended_completion_gain"] == 1.0
    assert result.completion_curve.iloc[-1]["certifiable_fraction"] == 1.0

