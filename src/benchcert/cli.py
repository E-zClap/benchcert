"""BenchCert command line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from benchcert.audit import audit_csv
from benchcert.completion import completion_curve
from benchcert.reports import write_audit_report, write_completion_report


app = typer.Typer(
    help="Audit whether benchmark evidence supports deployment decisions.",
    no_args_is_help=True,
)


def _split_csv(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise typer.BadParameter("Expected at least one comma-separated value")
    return items


def _split_costs(value: Optional[str]) -> list[float] | None:
    if value is None:
        return None
    try:
        return [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise typer.BadParameter("Costs must be comma-separated numbers") from exc


@app.command()
def audit(
    data: Path = typer.Argument(..., exists=True, dir_okay=False, help="Input CSV file."),
    evidence: str = typer.Option(..., "--evidence", help="Comma-separated evidence columns."),
    action: str = typer.Option(..., "--action", help="Deployment action column."),
    out: Path = typer.Option(Path("report"), "--out", help="Output report directory."),
    candidate_id: Optional[str] = typer.Option(None, "--candidate-id", help="Candidate id column."),
    rule: str = typer.Option("exact", "--rule", help="Fiber rule: exact, quantile, knn, error-window."),
    quantile_bins: int = typer.Option(5, "--quantile-bins", help="Bins for quantile fibers."),
    k: int = typer.Option(5, "--k", help="Neighbors for kNN fibers."),
    window: Optional[float] = typer.Option(None, "--window", help="Tolerance for error-window fibers."),
) -> None:
    """Run a deployment-completeness audit."""

    result = audit_csv(
        data,
        evidence_columns=_split_csv(evidence),
        action_column=action,
        candidate_id_column=candidate_id,
        rule=rule,
        quantile_bins=quantile_bins,
        k=k,
        error_window=window,
    )
    paths = write_audit_report(result, out)
    _print_audit_summary(result.summary, paths["html"])


@app.command()
def complete(
    data: Path = typer.Argument(..., exists=True, dir_okay=False, help="Input CSV file."),
    evidence: str = typer.Option(..., "--evidence", help="Comma-separated evidence columns."),
    action: str = typer.Option(..., "--action", help="Deployment action column."),
    probes: str = typer.Option(..., "--probes", help="Comma-separated candidate probe columns."),
    costs: Optional[str] = typer.Option(None, "--costs", help="Comma-separated probe costs."),
    out: Path = typer.Option(Path("report"), "--out", help="Output report directory."),
    candidate_id: Optional[str] = typer.Option(None, "--candidate-id", help="Candidate id column."),
    rule: str = typer.Option("exact", "--rule", help="Fiber rule: exact, quantile, knn, error-window."),
    quantile_bins: int = typer.Option(5, "--quantile-bins", help="Bins for quantile fibers."),
    k: int = typer.Option(5, "--k", help="Neighbors for kNN fibers."),
    window: Optional[float] = typer.Option(None, "--window", help="Tolerance for error-window fibers."),
) -> None:
    """Rank candidate probes and write a completion curve."""

    frame = pd.read_csv(data)
    result = completion_curve(
        frame,
        evidence_columns=_split_csv(evidence),
        action_column=action,
        probe_columns=_split_csv(probes),
        costs=_split_costs(costs),
        candidate_id_column=candidate_id,
        rule=rule,
        quantile_bins=quantile_bins,
        k=k,
        error_window=window,
    )
    paths = write_completion_report(result, out)
    _print_audit_summary(result.base_audit.summary, paths["completion_html"])
    typer.echo(f"Recommended next probe: {result.recommended_probe}")


def _print_audit_summary(summary: dict[str, object], html_path: Path) -> None:
    typer.echo("BenchCert audit")
    typer.echo(f"Certifiable fraction: {100 * float(summary['certifiable_fraction']):.1f}%")
    typer.echo(f"Ambiguous fraction: {100 * float(summary['ambiguous_fraction']):.1f}%")
    typer.echo(f"Mixed fibers: {summary['mixed_fibers']}")
    typer.echo(
        "Best benchmark-only decision risk: "
        f"{float(summary['best_benchmark_only_decision_risk']):.3f}"
    )
    typer.echo(f"HTML report: {html_path}")


if __name__ == "__main__":
    app()

