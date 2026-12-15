"""Versioned model-bundle persistence.

``bundle`` holds the template's generic save/load contract; ``exit_risk``
builds the project's promoted position-exit artifact in that same format.
"""

from dsm_project.artifacts.bundle import ModelBundle, load_bundle, save_bundle

__all__ = ["ModelBundle", "load_bundle", "save_bundle"]
