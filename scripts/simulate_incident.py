"""Replay the value-units incident against the served exit-risk artifact.

Example::

    uv run python scripts/simulate_incident.py --artifact artifacts/exit-risk/v1.0.0

prints a JSON record of detection, diagnosis, impact and recovery, and writes
it to ``docs/incidents/value-units-exercise.json``. See ``docs/OPERATIONS.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dsm_project.monitoring import configure_logging
from dsm_project.monitoring.incident import run_value_units_incident


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--panel", default="data/processed/13f")
    parser.add_argument("--quarter", default=None, help="default: latest quarter")
    parser.add_argument("--output", default="docs/incidents/value-units-exercise.json")
    arguments = parser.parse_args()
    configure_logging()
    record = run_value_units_incident(
        arguments.artifact, arguments.panel, arguments.quarter
    )
    text = json.dumps(record, indent=2, sort_keys=True)
    Path(arguments.output).parent.mkdir(parents=True, exist_ok=True)
    Path(arguments.output).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
