"""Integration checks on the committed processed 13F panel."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from dsm_project.data.thirteenf import HoldingsPanel, load_processed_panel

PROCESSED = Path(__file__).parents[1] / "data/processed/13f"


@pytest.fixture(scope="module")
def panel() -> HoldingsPanel:
    return load_processed_panel(PROCESSED)


def test_manifest_records_every_source_archive() -> None:
    manifest = json.loads((PROCESSED / "manifest.json").read_text())
    assert len(manifest["sources"]) == manifest["parameters"]["quarters"]
    for source in manifest["sources"]:
        assert source["url"].startswith("https://www.sec.gov/")
        assert len(source["sha256"]) == 64


def test_panel_keys_and_coverage(panel: HoldingsPanel) -> None:
    assert len(panel.periods) == 8
    assert panel.periods == sorted(panel.periods)
    assert all(
        b == a + 1 for a, b in zip(panel.periods[:-1], panel.periods[1:], strict=True)
    )
    assert panel.funds["cik"].is_unique
    assert panel.securities["cusip"].is_unique
    assert set(panel.positions["cusip"]) <= set(panel.securities["cusip"])
    assert set(panel.positions["cik"]) <= set(panel.funds["cik"])


def test_stock_quarters_are_consistent(panel: HoldingsPanel) -> None:
    stocks = panel.stock_quarters.dropna(subset=["n_panel_t"])
    assert (stocks["n_panel_t"] <= stocks["n_holders"]).all()
    assert (stocks["n_panel_t"] <= stocks["panel_size"]).all()
    # Sampled funds are a subset of all filers, so sample counts never exceed
    # the all-filer holder counts.
    sample_counts = panel.positions.groupby(["cusip", "period"]).size()
    merged = (
        sample_counts.rename("sample")
        .reset_index()
        .merge(panel.stock_quarters, on=["cusip", "period"])
    )
    assert (merged["sample"] <= merged["n_holders"]).all()
    assert isinstance(panel.periods[0], pd.Period)
