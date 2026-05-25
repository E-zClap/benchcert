from __future__ import annotations

import io
import json
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from benchcert.audit import audit_dataframe
from benchcert.completion import completion_curve
from benchcert.reports import write_completion_report


st.set_page_config(page_title="BenchCert", layout="wide")
st.title("BenchCert")
st.caption("Deployment-completeness audits for benchmark claims.")

uploaded = st.file_uploader("CSV file", type=["csv"])

if uploaded is None:
    st.stop()

data = pd.read_csv(uploaded)
columns = list(data.columns)

left, right = st.columns([1, 1])
with left:
    evidence = st.multiselect("Evidence columns", columns, default=columns[1:3])
    action = st.selectbox("Deployment action", columns, index=min(4, len(columns) - 1))
    candidate_id = st.selectbox("Candidate id", [""] + columns, index=0)
with right:
    rule = st.selectbox("Fiber rule", ["exact", "quantile", "knn", "error-window"])
    quantile_bins = st.number_input("Quantile bins", min_value=2, max_value=20, value=5, step=1)
    k = st.number_input("kNN neighbors", min_value=1, max_value=max(1, len(data)), value=min(5, len(data)), step=1)
    window = st.number_input("Error window", min_value=0.0, value=0.0, step=0.01)

available_probes = [col for col in columns if col not in set(evidence + [action, candidate_id])]
probes = st.multiselect("Candidate probes", available_probes)

run = st.button("Run audit", type="primary")
if not run:
    st.stop()

audit = audit_dataframe(
    data,
    evidence_columns=evidence,
    action_column=action,
    candidate_id_column=candidate_id or None,
    rule=rule,
    quantile_bins=int(quantile_bins),
    k=int(k),
    error_window=None if rule != "error-window" or window == 0 else float(window),
)

summary = audit.summary
m1, m2, m3, m4 = st.columns(4)
m1.metric("Certifiable", f"{100 * summary['certifiable_fraction']:.1f}%")
m2.metric("Ambiguous", f"{100 * summary['ambiguous_fraction']:.1f}%")
m3.metric("Mixed fibers", f"{summary['mixed_fibers']}")
m4.metric("Decision risk", f"{summary['best_benchmark_only_decision_risk']:.3f}")

status_counts = pd.DataFrame(
    {
        "status": ["certifiable", "ambiguous"],
        "candidates": [summary["certifiable_candidates"], summary["ambiguous_candidates"]],
    }
)
st.bar_chart(status_counts.set_index("status"))

mixed = audit.fiber_table[~audit.fiber_table["certifiable"]].sort_values(
    ["minority_count", "size"],
    ascending=False,
)
st.subheader("Top mixed fibers")
st.dataframe(mixed.head(20), use_container_width=True, hide_index=True)

st.subheader("Ambiguous cases")
st.dataframe(audit.ambiguous_cases.head(50), use_container_width=True, hide_index=True)

download_payload = {
    "summary": summary,
    "config": audit.config,
}
st.download_button(
    "Download summary JSON",
    data=json.dumps(download_payload, indent=2),
    file_name="benchcert_summary.json",
    mime="application/json",
)

if probes:
    completion = completion_curve(
        data,
        evidence_columns=evidence,
        action_column=action,
        probe_columns=probes,
        candidate_id_column=candidate_id or None,
        rule=rule,
        quantile_bins=int(quantile_bins),
        k=int(k),
        error_window=None if rule != "error-window" or window == 0 else float(window),
    )
    st.subheader("Completion curve")
    st.line_chart(completion.completion_curve.set_index("cumulative_cost")["certifiable_fraction"])
    st.subheader("Probe ranking")
    st.dataframe(completion.probe_table, use_container_width=True, hide_index=True)
    st.info(f"Recommended next probe: {completion.recommended_probe}")

    with tempfile.TemporaryDirectory() as temp_dir:
        paths = write_completion_report(completion, temp_dir)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, path in paths.items():
                archive.write(path, arcname=Path(path).name)
        st.download_button(
            "Download report ZIP",
            data=buffer.getvalue(),
            file_name="benchcert_report.zip",
            mime="application/zip",
        )

