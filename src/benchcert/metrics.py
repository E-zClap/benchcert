"""Deployment-completeness metrics."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class MetricTables:
    summary: dict[str, object]
    fiber_table: pd.DataFrame
    candidate_table: pd.DataFrame


def summarize_memberships(
    memberships: pd.DataFrame,
    actions: pd.Series,
    *,
    n_candidates: int,
) -> MetricTables:
    """Summarize purity, ambiguity, and majority-decision risk by fiber."""

    action_by_index = actions.reset_index(drop=True)
    member_actions = memberships.copy()
    member_actions["member_action"] = member_actions["member_index"].map(action_by_index)

    fiber_rows: list[dict[str, object]] = []
    for fiber_id, group in member_actions.groupby("fiber_id", sort=False):
        counts = group["member_action"].astype(str).value_counts(dropna=False)
        majority_action = str(counts.index[0])
        majority_count = int(counts.iloc[0])
        size = int(len(group))
        n_actions = int(len(counts))
        certifiable = n_actions == 1
        risk = 0.0 if size == 0 else 1.0 - majority_count / size
        anchors = group[["anchor_index", "anchor_id"]].drop_duplicates()
        anchor_index = int(anchors.iloc[0]["anchor_index"])
        anchor_id = str(anchors.iloc[0]["anchor_id"])

        fiber_rows.append(
            {
                "fiber_id": fiber_id,
                "fiber_key": str(group["fiber_key"].iloc[0]),
                "anchor_index": anchor_index,
                "anchor_id": anchor_id,
                "size": size,
                "n_actions": n_actions,
                "actions": ";".join(str(item) for item in counts.index),
                "action_counts": ";".join(f"{idx}:{int(val)}" for idx, val in counts.items()),
                "majority_action": majority_action,
                "majority_count": majority_count,
                "minority_count": int(size - majority_count),
                "certifiable": bool(certifiable),
                "benchmark_only_decision_risk": float(risk),
                "member_ids": ";".join(str(v) for v in group["member_id"].tolist()),
            }
        )

    fiber_table = pd.DataFrame(fiber_rows)
    if fiber_table.empty:
        raise ValueError("No fibers were constructed")

    candidate_table = _candidate_table(memberships, fiber_table, action_by_index)
    certifiable_candidates = int(candidate_table["certifiable"].sum())
    ambiguous_candidates = int(len(candidate_table) - certifiable_candidates)
    mixed_fibers = int((~fiber_table["certifiable"]).sum())
    risk = float(candidate_table["benchmark_only_decision_risk"].mean()) if len(candidate_table) else 0.0

    summary = {
        "n_candidates": int(n_candidates),
        "n_fibers": int(len(fiber_table)),
        "certifiable_candidates": certifiable_candidates,
        "ambiguous_candidates": ambiguous_candidates,
        "certifiable_fraction": certifiable_candidates / n_candidates,
        "ambiguous_fraction": ambiguous_candidates / n_candidates,
        "mixed_fibers": mixed_fibers,
        "best_benchmark_only_decision_risk": risk,
    }

    return MetricTables(summary=summary, fiber_table=fiber_table, candidate_table=candidate_table)


def _candidate_table(
    memberships: pd.DataFrame,
    fiber_table: pd.DataFrame,
    actions: pd.Series,
) -> pd.DataFrame:
    status = fiber_table[
        [
            "fiber_id",
            "anchor_index",
            "anchor_id",
            "size",
            "n_actions",
            "majority_action",
            "certifiable",
            "benchmark_only_decision_risk",
        ]
    ].copy()

    partition_like = bool((memberships["anchor_index"] == memberships["member_index"]).all())
    if partition_like:
        # Exact and quantile partitions have one row per candidate in memberships,
        # while each fiber summary stores only the first anchor. Expand status to
        # every candidate assigned to that partition.
        rows = []
        by_fiber = status.set_index("fiber_id")
        for _, member in memberships.iterrows():
            row = by_fiber.loc[member["fiber_id"]].to_dict()
            row["fiber_id"] = str(member["fiber_id"])
            row["candidate_index"] = int(member["member_index"])
            row["candidate_id"] = str(member["member_id"])
            rows.append(row)
        candidate_table = pd.DataFrame(rows).drop_duplicates("candidate_index")
    else:
        candidate_table = status.rename(
            columns={"anchor_index": "candidate_index", "anchor_id": "candidate_id"}
        )

    candidate_table["action"] = candidate_table["candidate_index"].map(actions).astype(str)
    cols = [
        "candidate_index",
        "candidate_id",
        "action",
        "fiber_id",
        "size",
        "n_actions",
        "majority_action",
        "certifiable",
        "benchmark_only_decision_risk",
    ]
    return candidate_table[cols].sort_values("candidate_index").reset_index(drop=True)
