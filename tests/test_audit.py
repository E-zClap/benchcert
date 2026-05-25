import pandas as pd

from benchcert import audit_dataframe


def test_exact_audit_finds_mixed_fibers():
    data = pd.DataFrame(
        {
            "candidate_id": ["a", "b", "c", "d"],
            "score_bin": ["high", "high", "low", "low"],
            "label": ["yes", "yes", "no", "no"],
            "action": ["deploy", "hold", "hold", "hold"],
        }
    )

    result = audit_dataframe(
        data,
        evidence_columns=["score_bin", "label"],
        action_column="action",
        candidate_id_column="candidate_id",
    )

    assert result.summary["n_candidates"] == 4
    assert result.summary["mixed_fibers"] == 1
    assert result.summary["certifiable_candidates"] == 2
    assert result.summary["ambiguous_candidates"] == 2
    assert result.summary["best_benchmark_only_decision_risk"] == 0.25


def test_quantile_rule_runs_on_numeric_evidence():
    data = pd.DataFrame(
        {
            "score": [0.1, 0.2, 0.8, 0.9],
            "action": ["hold", "hold", "deploy", "deploy"],
        }
    )

    result = audit_dataframe(
        data,
        evidence_columns=["score"],
        action_column="action",
        rule="quantile",
        quantile_bins=2,
    )

    assert result.summary["certifiable_fraction"] == 1.0


def test_knn_rule_uses_local_fibers():
    data = pd.DataFrame(
        {
            "score": [0.1, 0.11, 0.9, 0.91],
            "action": ["hold", "hold", "deploy", "deploy"],
        }
    )

    result = audit_dataframe(
        data,
        evidence_columns=["score"],
        action_column="action",
        rule="knn",
        k=2,
    )

    assert result.summary["certifiable_fraction"] == 1.0

