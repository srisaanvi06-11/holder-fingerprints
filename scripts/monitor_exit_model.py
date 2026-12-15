"""Write the quarterly monitoring report for an exit-risk artifact.

Example::

    uv run python scripts/monitor_exit_model.py --artifact artifacts/exit-risk/v1.0.0

prints the table and writes ``docs/monitoring/exit-risk-quarterly.{csv,md}``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dsm_project.monitoring.quarterly import quarterly_monitoring


def to_markdown(table: pd.DataFrame) -> str:
    """Render a small table as GitHub Markdown without extra dependencies."""

    def cell(value: object) -> str:
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.3f}"
        return str(value)

    header = "| " + " | ".join(table.columns) + " |"
    rule = "| " + " | ".join("---" for _ in table.columns) + " |"
    body = [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in table.itertuples(index=False)
    ]
    return "\n".join([header, rule, *body]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--panel", default="data/processed/13f")
    parser.add_argument("--output-dir", default="docs/monitoring")
    arguments = parser.parse_args()
    table = quarterly_monitoring(arguments.artifact, arguments.panel)
    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "exit-risk-quarterly.csv", index=False)
    (output / "exit-risk-quarterly.md").write_text(to_markdown(table))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
