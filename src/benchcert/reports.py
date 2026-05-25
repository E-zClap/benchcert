"""HTML, JSON, and CSV report writers."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd

from benchcert.audit import AuditResult
from benchcert.completion import CompletionResult


def write_audit_report(result: AuditResult, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_path = out / "summary.json"
    fiber_path = out / "fiber_table.csv"
    ambiguous_path = out / "ambiguous_cases.csv"
    html_path = out / "report.html"

    summary_payload = {
        "summary": result.summary,
        "config": result.config,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    result.fiber_table.to_csv(fiber_path, index=False)
    result.ambiguous_cases.to_csv(ambiguous_path, index=False)
    html_path.write_text(_audit_html(result), encoding="utf-8")

    return {
        "summary": summary_path,
        "fiber_table": fiber_path,
        "ambiguous_cases": ambiguous_path,
        "html": html_path,
    }


def write_completion_report(result: CompletionResult, out_dir: str | Path) -> dict[str, Path]:
    paths = write_audit_report(result.base_audit, out_dir)
    out = Path(out_dir)
    completion_summary_path = out / "completion_summary.json"
    probe_table_path = out / "probe_table.csv"
    curve_path = out / "completion_curve.csv"
    html_path = out / "completion_report.html"

    completion_summary_path.write_text(
        json.dumps(result.summary, indent=2),
        encoding="utf-8",
    )
    result.probe_table.to_csv(probe_table_path, index=False)
    result.completion_curve.to_csv(curve_path, index=False)
    html_path.write_text(_completion_html(result), encoding="utf-8")

    paths.update(
        {
            "completion_summary": completion_summary_path,
            "probe_table": probe_table_path,
            "completion_curve": curve_path,
            "completion_html": html_path,
        }
    )
    return paths


def _pct(value: object) -> str:
    try:
        return f"{100 * float(value):.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _num(value: object) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "n/a"


def _table_html(data: pd.DataFrame, *, max_rows: int = 20) -> str:
    if data.empty:
        return "<p>No rows.</p>"
    return data.head(max_rows).to_html(index=False, escape=True, border=0)


def _shell(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    body {{
      color: #1f2937;
      font-family: Arial, Helvetica, sans-serif;
      line-height: 1.5;
      margin: 0;
      background: #f8fafc;
    }}
    main {{
      max-width: 1080px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }}
    h1, h2 {{
      color: #111827;
      line-height: 1.15;
    }}
    .metrics {{
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      margin: 20px 0;
    }}
    .metric {{
      background: #ffffff;
      border: 1px solid #d1d5db;
      border-radius: 8px;
      padding: 14px;
    }}
    .metric span {{
      color: #6b7280;
      display: block;
      font-size: 13px;
    }}
    .metric strong {{
      display: block;
      font-size: 24px;
      margin-top: 4px;
    }}
    table {{
      background: #ffffff;
      border-collapse: collapse;
      width: 100%;
    }}
    th, td {{
      border-bottom: 1px solid #e5e7eb;
      font-size: 13px;
      padding: 8px 10px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: #eef2f7;
      color: #111827;
      font-weight: 700;
    }}
    section {{
      margin-top: 28px;
    }}
    code {{
      background: #e5e7eb;
      border-radius: 4px;
      padding: 2px 4px;
    }}
  </style>
</head>
<body>
<main>
{body}
</main>
</body>
</html>
"""


def _audit_html(result: AuditResult) -> str:
    summary = result.summary
    mixed = result.fiber_table[~result.fiber_table["certifiable"]].sort_values(
        ["minority_count", "size"],
        ascending=False,
    )
    body = f"""
<h1>BenchCert Audit</h1>
<div class="metrics">
  <div class="metric"><span>Certifiable fraction</span><strong>{_pct(summary["certifiable_fraction"])}</strong></div>
  <div class="metric"><span>Ambiguous fraction</span><strong>{_pct(summary["ambiguous_fraction"])}</strong></div>
  <div class="metric"><span>Mixed fibers</span><strong>{escape(str(summary["mixed_fibers"]))}</strong></div>
  <div class="metric"><span>Benchmark-only decision risk</span><strong>{_num(summary["best_benchmark_only_decision_risk"])}</strong></div>
</div>
<section>
  <h2>Configuration</h2>
  <p><code>{escape(json.dumps(result.config))}</code></p>
</section>
<section>
  <h2>Top Mixed Fibers</h2>
  {_table_html(mixed)}
</section>
<section>
  <h2>Ambiguous Cases</h2>
  {_table_html(result.ambiguous_cases)}
</section>
"""
    return _shell("BenchCert Audit", body)


def _completion_html(result: CompletionResult) -> str:
    base = result.base_audit.summary
    summary = result.summary
    body = f"""
<h1>BenchCert Completion Audit</h1>
<div class="metrics">
  <div class="metric"><span>Base certifiable fraction</span><strong>{_pct(base["certifiable_fraction"])}</strong></div>
  <div class="metric"><span>Base ambiguous fraction</span><strong>{_pct(base["ambiguous_fraction"])}</strong></div>
  <div class="metric"><span>Recommended next probe</span><strong>{escape(str(summary["recommended_probe"]))}</strong></div>
  <div class="metric"><span>Completion gain</span><strong>{_pct(summary["recommended_completion_gain"])}</strong></div>
</div>
<section>
  <h2>Probe Ranking</h2>
  {_table_html(result.probe_table)}
</section>
<section>
  <h2>Completion Curve</h2>
  {_table_html(result.completion_curve)}
</section>
<section>
  <h2>Top Mixed Fibers</h2>
  {_table_html(result.base_audit.fiber_table[~result.base_audit.fiber_table["certifiable"]])}
</section>
"""
    return _shell("BenchCert Completion Audit", body)

