"""Probe-selection and completion-curve utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from benchcert.audit import AuditResult, audit_dataframe
from benchcert.fibers import validate_columns


@dataclass(frozen=True)
class CompletionResult:
    """Completion audit output."""

    base_audit: AuditResult
    summary: dict[str, object]
    probe_table: pd.DataFrame
    completion_curve: pd.DataFrame
    recommended_probe: str | None


def completion_curve(
    data: pd.DataFrame,
    *,
    evidence_columns: Iterable[str],
    action_column: str,
    probe_columns: Iterable[str],
    costs: Iterable[float] | None = None,
    candidate_id_column: str | None = None,
    rule: str = "exact",
    quantile_bins: int = 5,
    k: int = 5,
    error_window: float | None = None,
) -> CompletionResult:
    """Evaluate added probes and build a greedy completion curve."""

    evidence = validate_columns(data, evidence_columns, "evidence")
    probes = validate_columns(data, probe_columns, "probe")
    validate_columns(data, [action_column], "action")

    cost_values = list(costs) if costs is not None else [1.0] * len(probes)
    if len(cost_values) != len(probes):
        raise ValueError("costs must have the same length as probe_columns")
    if any(float(cost) <= 0 for cost in cost_values):
        raise ValueError("all costs must be positive")
    cost_by_probe = {probe: float(cost) for probe, cost in zip(probes, cost_values)}

    base = audit_dataframe(
        data,
        evidence_columns=evidence,
        action_column=action_column,
        candidate_id_column=candidate_id_column,
        rule=rule,
        quantile_bins=quantile_bins,
        k=k,
        error_window=error_window,
    )
    base_fraction = float(base.summary["certifiable_fraction"])

    probe_rows = []
    for probe in probes:
        audit = _audit_with_extra(
            data,
            evidence,
            [probe],
            action_column,
            candidate_id_column,
            rule,
            quantile_bins,
            k,
            error_window,
        )
        fraction = float(audit.summary["certifiable_fraction"])
        gain = fraction - base_fraction
        cost = cost_by_probe[probe]
        probe_rows.append(
            {
                "probe": probe,
                "cost": cost,
                "certifiable_fraction": fraction,
                "ambiguous_fraction": float(audit.summary["ambiguous_fraction"]),
                "completion_gain": gain,
                "gain_per_cost": gain / cost,
                "mixed_fibers": int(audit.summary["mixed_fibers"]),
            }
        )
    probe_table = pd.DataFrame(probe_rows).sort_values(
        ["gain_per_cost", "completion_gain", "probe"],
        ascending=[False, False, True],
    )

    curve = _greedy_curve(
        data,
        evidence,
        probes,
        cost_by_probe,
        action_column,
        candidate_id_column,
        rule,
        quantile_bins,
        k,
        error_window,
        base_fraction,
    )

    recommended_probe = None if probe_table.empty else str(probe_table.iloc[0]["probe"])
    summary = {
        "base_certifiable_fraction": base_fraction,
        "base_ambiguous_fraction": float(base.summary["ambiguous_fraction"]),
        "recommended_probe": recommended_probe,
        "recommended_completion_gain": None
        if probe_table.empty
        else float(probe_table.iloc[0]["completion_gain"]),
        "recommended_gain_per_cost": None
        if probe_table.empty
        else float(probe_table.iloc[0]["gain_per_cost"]),
        "n_probes": len(probes),
    }
    return CompletionResult(
        base_audit=base,
        summary=summary,
        probe_table=probe_table.reset_index(drop=True),
        completion_curve=curve,
        recommended_probe=recommended_probe,
    )


def _audit_with_extra(
    data: pd.DataFrame,
    evidence: list[str],
    added: list[str],
    action_column: str,
    candidate_id_column: str | None,
    rule: str,
    quantile_bins: int,
    k: int,
    error_window: float | None,
) -> AuditResult:
    return audit_dataframe(
        data,
        evidence_columns=evidence + added,
        action_column=action_column,
        candidate_id_column=candidate_id_column,
        rule=rule,
        quantile_bins=quantile_bins,
        k=k,
        error_window=error_window,
    )


def _greedy_curve(
    data: pd.DataFrame,
    evidence: list[str],
    probes: list[str],
    cost_by_probe: dict[str, float],
    action_column: str,
    candidate_id_column: str | None,
    rule: str,
    quantile_bins: int,
    k: int,
    error_window: float | None,
    base_fraction: float,
) -> pd.DataFrame:
    rows = [
        {
            "step": 0,
            "selected_probe": "",
            "active_probes": "",
            "added_cost": 0.0,
            "cumulative_cost": 0.0,
            "certifiable_fraction": base_fraction,
            "ambiguous_fraction": 1.0 - base_fraction,
            "marginal_gain": 0.0,
        }
    ]
    selected: list[str] = []
    remaining = list(probes)
    current_fraction = base_fraction
    cumulative_cost = 0.0

    while remaining:
        candidates = []
        for probe in remaining:
            audit = _audit_with_extra(
                data,
                evidence,
                selected + [probe],
                action_column,
                candidate_id_column,
                rule,
                quantile_bins,
                k,
                error_window,
            )
            fraction = float(audit.summary["certifiable_fraction"])
            gain = fraction - current_fraction
            cost = cost_by_probe[probe]
            candidates.append((gain / cost, gain, fraction, probe, audit))

        _, gain, fraction, chosen, audit = sorted(
            candidates,
            key=lambda item: (item[0], item[1], item[3]),
            reverse=True,
        )[0]
        selected.append(chosen)
        remaining.remove(chosen)
        cumulative_cost += cost_by_probe[chosen]
        current_fraction = fraction
        rows.append(
            {
                "step": len(selected),
                "selected_probe": chosen,
                "active_probes": ",".join(selected),
                "added_cost": cost_by_probe[chosen],
                "cumulative_cost": cumulative_cost,
                "certifiable_fraction": fraction,
                "ambiguous_fraction": float(audit.summary["ambiguous_fraction"]),
                "marginal_gain": gain,
            }
        )

    return pd.DataFrame(rows)

