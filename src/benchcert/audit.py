"""Public audit API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from benchcert.fibers import build_memberships, candidate_ids, validate_columns
from benchcert.metrics import summarize_memberships


@dataclass(frozen=True)
class AuditResult:
    """Deployment-completeness audit output."""

    summary: dict[str, object]
    fiber_table: pd.DataFrame
    ambiguous_cases: pd.DataFrame
    candidate_table: pd.DataFrame
    config: dict[str, object]


def audit_csv(
    path: str | Path,
    *,
    evidence_columns: Iterable[str],
    action_column: str,
    candidate_id_column: str | None = None,
    rule: str = "exact",
    quantile_bins: int = 5,
    k: int = 5,
    error_window: float | None = None,
) -> AuditResult:
    data = pd.read_csv(path)
    return audit_dataframe(
        data,
        evidence_columns=evidence_columns,
        action_column=action_column,
        candidate_id_column=candidate_id_column,
        rule=rule,
        quantile_bins=quantile_bins,
        k=k,
        error_window=error_window,
    )


def audit_dataframe(
    data: pd.DataFrame,
    *,
    evidence_columns: Iterable[str],
    action_column: str,
    candidate_id_column: str | None = None,
    rule: str = "exact",
    quantile_bins: int = 5,
    k: int = 5,
    error_window: float | None = None,
) -> AuditResult:
    """Audit whether evidence determines the deployment action."""

    evidence = validate_columns(data, evidence_columns, "evidence")
    validate_columns(data, [action_column], "action")
    if candidate_id_column:
        validate_columns(data, [candidate_id_column], "candidate id")

    ids = candidate_ids(data, candidate_id_column)
    memberships = build_memberships(
        data,
        evidence,
        rule=rule,
        candidate_id_column=candidate_id_column,
        quantile_bins=quantile_bins,
        k=k,
        error_window=error_window,
    )
    metrics = summarize_memberships(
        memberships.memberships,
        data[action_column],
        n_candidates=len(data),
    )

    original = data.reset_index(drop=True).copy()
    original["_benchcert_candidate_id"] = ids
    ambiguous = metrics.candidate_table[~metrics.candidate_table["certifiable"]].copy()
    ambiguous_cases = ambiguous.merge(
        original,
        left_on="candidate_index",
        right_index=True,
        how="left",
    )

    config = {
        "evidence_columns": evidence,
        "action_column": action_column,
        "candidate_id_column": candidate_id_column,
        "fiber_rule": memberships.rule,
        "quantile_bins": quantile_bins,
        "k": k,
        "error_window": error_window,
    }

    return AuditResult(
        summary=metrics.summary,
        fiber_table=metrics.fiber_table,
        ambiguous_cases=ambiguous_cases,
        candidate_table=metrics.candidate_table,
        config=config,
    )

