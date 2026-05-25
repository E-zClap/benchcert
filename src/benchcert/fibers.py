"""Evidence-fiber construction rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


SUPPORTED_FIBER_RULES = {"exact", "quantile", "knn", "error-window"}


@dataclass(frozen=True)
class FiberMembership:
    """Long-form candidate-to-fiber memberships.

    For exact and quantile rules, fibers form a partition. For kNN and
    error-window rules, each candidate anchors an overlapping local fiber.
    """

    memberships: pd.DataFrame
    rule: str
    evidence_columns: list[str]


def validate_columns(data: pd.DataFrame, columns: Iterable[str], role: str) -> list[str]:
    names = [col.strip() for col in columns if col and col.strip()]
    missing = [col for col in names if col not in data.columns]
    if missing:
        raise ValueError(f"Missing {role} column(s): {', '.join(missing)}")
    if not names:
        raise ValueError(f"At least one {role} column is required")
    return names


def candidate_ids(data: pd.DataFrame, candidate_id_column: str | None = None) -> pd.Series:
    if candidate_id_column:
        validate_columns(data, [candidate_id_column], "candidate id")
        return data[candidate_id_column].astype(str).reset_index(drop=True)
    return pd.Series([str(i) for i in range(len(data))], name="candidate_id")


def build_memberships(
    data: pd.DataFrame,
    evidence_columns: Iterable[str],
    *,
    rule: str = "exact",
    candidate_id_column: str | None = None,
    quantile_bins: int = 5,
    k: int = 5,
    error_window: float | None = None,
) -> FiberMembership:
    """Build evidence-fiber memberships for the requested rule."""

    normalized_rule = rule.lower().replace("_", "-")
    if normalized_rule not in SUPPORTED_FIBER_RULES:
        raise ValueError(
            f"Unsupported fiber rule '{rule}'. Choose one of: "
            f"{', '.join(sorted(SUPPORTED_FIBER_RULES))}"
        )

    evidence = validate_columns(data, evidence_columns, "evidence")
    if data.empty:
        raise ValueError("Cannot audit an empty dataset")

    ids = candidate_ids(data, candidate_id_column)

    if normalized_rule == "exact":
        memberships = _partition_memberships(data, evidence, ids, _exact_keys(data, evidence))
    elif normalized_rule == "quantile":
        keys = _quantile_keys(data, evidence, quantile_bins)
        memberships = _partition_memberships(data, evidence, ids, keys)
    elif normalized_rule == "knn":
        memberships = _knn_memberships(data, evidence, ids, k)
    else:
        memberships = _error_window_memberships(data, evidence, ids, error_window)

    return FiberMembership(memberships=memberships, rule=normalized_rule, evidence_columns=evidence)


def _value_token(value: object) -> str:
    if pd.isna(value):
        return "<missing>"
    return str(value)


def _exact_keys(data: pd.DataFrame, evidence: list[str]) -> pd.Series:
    return data[evidence].apply(lambda row: " | ".join(_value_token(v) for v in row), axis=1)


def _quantile_keys(data: pd.DataFrame, evidence: list[str], quantile_bins: int) -> pd.Series:
    if quantile_bins < 2:
        raise ValueError("quantile_bins must be at least 2")

    transformed = pd.DataFrame(index=data.index)
    for col in evidence:
        values = data[col]
        if is_numeric_dtype(values):
            non_missing = values.dropna()
            if non_missing.nunique() <= 1:
                transformed[col] = values.map(_value_token)
            else:
                bins = min(quantile_bins, int(non_missing.nunique()))
                ranked = values.rank(method="first")
                labels = pd.qcut(ranked, q=bins, duplicates="drop").astype(str)
                transformed[col] = labels.where(values.notna(), "<missing>")
        else:
            transformed[col] = values.map(_value_token)
    return transformed.apply(lambda row: " | ".join(str(v) for v in row), axis=1)


def _partition_memberships(
    data: pd.DataFrame,
    evidence: list[str],
    ids: pd.Series,
    keys: pd.Series,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    key_to_number = {key: pos for pos, key in enumerate(pd.Series(keys).drop_duplicates(), start=1)}
    fiber_ids = [f"fiber-{key_to_number[key]}" for key in keys]

    for row_index, (candidate_id, fiber_id, key) in enumerate(zip(ids, fiber_ids, keys)):
        rows.append(
            {
                "fiber_id": fiber_id,
                "fiber_key": str(key),
                "anchor_index": row_index,
                "anchor_id": candidate_id,
                "member_index": row_index,
                "member_id": candidate_id,
            }
        )
    return pd.DataFrame(rows)


def _feature_matrix(data: pd.DataFrame, evidence: list[str]) -> np.ndarray:
    features = data[evidence].copy()
    numeric = [col for col in evidence if is_numeric_dtype(features[col])]
    categorical = [col for col in evidence if col not in numeric]

    parts: list[pd.DataFrame] = []
    if numeric:
        num = features[numeric].copy()
        num = num.fillna(num.median(numeric_only=True)).fillna(0.0)
        scaled = StandardScaler().fit_transform(num.to_numpy(dtype=float))
        parts.append(pd.DataFrame(scaled, index=data.index, columns=numeric))
    if categorical:
        cat = pd.get_dummies(features[categorical].astype("string").fillna("<missing>"), dummy_na=False)
        parts.append(cat.astype(float))

    if not parts:
        raise ValueError("No usable evidence columns")
    return pd.concat(parts, axis=1).to_numpy(dtype=float)


def _knn_memberships(data: pd.DataFrame, evidence: list[str], ids: pd.Series, k: int) -> pd.DataFrame:
    if k < 1:
        raise ValueError("k must be at least 1")

    matrix = _feature_matrix(data, evidence)
    n_neighbors = min(k, len(data))
    neighbors = NearestNeighbors(n_neighbors=n_neighbors)
    neighbors.fit(matrix)
    _, indices = neighbors.kneighbors(matrix)

    rows: list[dict[str, object]] = []
    for anchor_index, member_indices in enumerate(indices):
        fiber_id = f"knn-{ids.iloc[anchor_index]}"
        for member_index in member_indices:
            rows.append(
                {
                    "fiber_id": fiber_id,
                    "fiber_key": f"k={n_neighbors}",
                    "anchor_index": int(anchor_index),
                    "anchor_id": ids.iloc[anchor_index],
                    "member_index": int(member_index),
                    "member_id": ids.iloc[int(member_index)],
                }
            )
    return pd.DataFrame(rows)


def _error_window_memberships(
    data: pd.DataFrame,
    evidence: list[str],
    ids: pd.Series,
    error_window: float | None,
) -> pd.DataFrame:
    numeric = [col for col in evidence if is_numeric_dtype(data[col])]
    categorical = [col for col in evidence if col not in numeric]

    tolerances: dict[str, float] = {}
    for col in numeric:
        if error_window is None:
            span = float(data[col].max() - data[col].min())
            tolerances[col] = 0.05 * span if span > 0 else 0.0
        else:
            tolerances[col] = float(error_window)

    rows: list[dict[str, object]] = []
    for anchor_index, anchor in data[evidence].reset_index(drop=True).iterrows():
        mask = pd.Series(True, index=data.index)
        for col in numeric:
            value = anchor[col]
            if pd.isna(value):
                mask &= data[col].isna()
            else:
                mask &= (data[col] - value).abs() <= tolerances[col]
        for col in categorical:
            value = anchor[col]
            if pd.isna(value):
                mask &= data[col].isna()
            else:
                mask &= data[col].eq(value)

        member_indices = np.flatnonzero(mask.to_numpy())
        if len(member_indices) == 0:
            member_indices = np.array([anchor_index])

        fiber_id = f"window-{ids.iloc[anchor_index]}"
        key = ", ".join(f"{col}=+/-{tol:g}" for col, tol in tolerances.items()) or "exact"
        for member_index in member_indices:
            rows.append(
                {
                    "fiber_id": fiber_id,
                    "fiber_key": key,
                    "anchor_index": int(anchor_index),
                    "anchor_id": ids.iloc[anchor_index],
                    "member_index": int(member_index),
                    "member_id": ids.iloc[int(member_index)],
                }
            )
    return pd.DataFrame(rows)

