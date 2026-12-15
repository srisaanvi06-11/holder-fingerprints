"""Refit the promoted exit-risk model and write a versioned artifact.

Example::

    uv run python scripts/build_exit_artifact.py --version 1.0.0

writes ``artifacts/exit-risk/v1.0.0/{model.joblib,metadata.json}``. The logic
lives in :mod:`dsm_project.artifacts.exit_risk`; this is a thin entry point.
"""

import sys

from dsm_project.cli import main

if __name__ == "__main__":
    sys.argv[1:1] = ["build-exit-artifact"]
    main()
