"""Tests for SEC 13F ingestion, panel construction, and task datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.data.thirteenf import (
    BREADTH_FEATURES,
    EXIT_FEATURES,
    HoldingsPanel,
    aggregate_positions,
    breadth_dataset,
    exit_dataset,
    fund_quarter_table,
    panel_breadth,
    portfolio_weights,
    read_13f_tables,
    sample_funds,
    select_holdings_filings,
    select_universe,
    stock_quarter_table,
    time_split,
)

FIXTURE = Path(__file__).parents[1] / "data/fixtures/13f_mini"
APPLE, MICROSOFT = "037833100", "594918104"
Q1, Q2 = pd.Period("2025Q1"), pd.Period("2025Q2")


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    return read_13f_tables(FIXTURE)


@pytest.fixture(scope="module")
def filings(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return select_holdings_filings(tables["submission"], tables["coverpage"])


@pytest.fixture(scope="module")
def positions(tables: dict[str, pd.DataFrame], filings: pd.DataFrame) -> pd.DataFrame:
    return aggregate_positions(tables["infotable"], filings)[0]


def test_reader_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_13f_tables(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        read_13f_tables(tmp_path)  # exists but has no tables


def test_reader_rejects_missing_columns(tmp_path: Path) -> None:
    for name in ("SUBMISSION.tsv", "COVERPAGE.tsv", "INFOTABLE.tsv"):
        (tmp_path / name).write_text("ACCESSION_NUMBER\n1\n")
    with pytest.raises(ValueError, match="missing required columns"):
        read_13f_tables(tmp_path)


def test_filing_selection_applies_type_deadline_and_latest_rules(
    filings: pd.DataFrame,
) -> None:
    chosen = set(
        zip(filings["cik"], filings["period"], filings["accession"], strict=True)
    )
    assert chosen == {
        (1001, Q1, "0001-25-000001"),  # original kept, amendment dropped
        (1003, Q1, "0003-25-000002"),  # later of two on-time filings
        (1001, Q2, "0001-25-000003"),
        (1003, Q2, "0003-25-000003"),
    }
    assert 1002 not in set(filings["cik"])  # late filer
    assert 1004 not in set(filings["cik"])  # notice report


def test_filing_selection_rejects_negative_deadline(
    tables: dict[str, pd.DataFrame],
) -> None:
    with pytest.raises(ValueError):
        select_holdings_filings(
            tables["submission"], tables["coverpage"], deadline_days=-1
        )


def test_positions_sum_lines_and_drop_options_bonds_and_bad_cusips(
    positions: pd.DataFrame,
) -> None:
    alpha_q1 = positions[(positions["cik"] == 1001) & (positions["period"] == Q1)]
    apple = alpha_q1[alpha_q1["cusip"] == APPLE].iloc[0]
    assert apple["value"] == 1500 and apple["shares"] == 15  # put line excluded
    assert set(alpha_q1["cusip"]) == {APPLE, MICROSOFT}  # PRN line excluded
    assert (positions["cusip"].str.len() == 9).all()
    assert not positions.duplicated(["cik", "period", "cusip"]).any()


def test_securities_table_names_each_cusip_once(
    tables: dict[str, pd.DataFrame], filings: pd.DataFrame
) -> None:
    securities = aggregate_positions(tables["infotable"], filings)[1]
    assert securities["cusip"].is_unique
    assert securities.set_index("cusip").loc[APPLE, "issuer_name"] == "APPLE INC"


def test_stock_and_fund_summaries(positions: pd.DataFrame) -> None:
    stocks = stock_quarter_table(positions).set_index(["cusip", "period"])
    assert stocks.loc[(APPLE, Q1), "n_holders"] == 2
    assert stocks.loc[(APPLE, Q2), "n_holders"] == 1
    funds = fund_quarter_table(positions).set_index(["cik", "period"])
    assert funds.loc[(1001, Q1), "n_positions"] == 2
    assert funds.loc[(1001, Q1), "total_value"] == 3500


def test_panel_breadth_counts_constant_panel(positions: pd.DataFrame) -> None:
    breadth = panel_breadth(positions).set_index("cusip")
    assert (breadth["panel_size"] == 2).all()
    assert breadth.loc[APPLE, "n_panel_t"] == 2
    assert breadth.loc[APPLE, "n_panel_next"] == 1
    assert breadth.loc[MICROSOFT, "n_panel_next"] == 2


def test_panel_breadth_skips_nonconsecutive_quarters(positions: pd.DataFrame) -> None:
    shifted = positions.copy()
    shifted.loc[shifted["period"] == Q2, "period"] = pd.Period("2025Q4")
    assert panel_breadth(shifted).empty


def test_universe_and_sample_are_reproducible(positions: pd.DataFrame) -> None:
    stocks = stock_quarter_table(positions)
    assert list(select_universe(stocks, period=Q1, n_stocks=1)) == [APPLE]
    funds = fund_quarter_table(positions)
    first = sample_funds(funds, period=Q1, n_funds=1, min_positions=1, random_state=3)
    second = sample_funds(funds, period=Q1, n_funds=1, min_positions=1, random_state=3)
    assert np.array_equal(first, second)
    with pytest.raises(ValueError):
        select_universe(stocks, period=Q1, n_stocks=0)
    with pytest.raises(ValueError):
        sample_funds(funds, period=Q1, n_funds=1, min_positions=5, max_positions=2)


def test_portfolio_weights_rows_sum_to_one(positions: pd.DataFrame) -> None:
    weights, ciks, cusips = portfolio_weights(positions, Q1)
    assert weights.shape == (len(ciks), len(cusips))
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    alpha = list(ciks).index(1001)
    np.testing.assert_allclose(weights[alpha, list(cusips).index(APPLE)], 1500 / 3500)


def _synthetic_panel() -> HoldingsPanel:
    """Four quarters, three funds, three stocks, with known exits."""

    periods = pd.period_range("2024Q1", "2024Q4", freq="Q")
    holdings = {
        # fund: list of stock sets per quarter
        1: [{"A", "B"}, {"A", "B"}, {"A"}, {"A"}],  # exits B at Q2 -> Q3
        2: [{"A", "C"}, {"A", "C"}, {"A", "C"}, {"C"}],  # exits A at Q3 -> Q4
        3: [{"B"}, {"B", "C"}, {"B", "C"}, set()],  # stops filing at Q4
    }
    rows = []
    for cik, quarters in holdings.items():
        for period, stocks in zip(periods, quarters, strict=True):
            for stock in stocks:
                rows.append((cik, period, stock, 100.0 * cik, 10.0))
    positions = pd.DataFrame(
        rows, columns=["cik", "period", "cusip", "value", "shares"]
    )
    stock_quarters = stock_quarter_table(positions).merge(
        panel_breadth(positions), on=["cusip", "period"], how="left"
    )
    return HoldingsPanel(
        positions=positions,
        stock_quarters=stock_quarters,
        fund_quarters=fund_quarter_table(positions),
        funds=pd.DataFrame({"cik": [1, 2, 3], "manager_name": ["a", "b", "c"]}),
        securities=pd.DataFrame({"cusip": ["A", "B", "C"]}),
    )


def test_exit_dataset_labels_and_observability() -> None:
    data = exit_dataset(_synthetic_panel())
    assert list(data.columns) == ["cik", "cusip", "period", *EXIT_FEATURES, "exit"]
    # Only quarters with both a previous and next quarter qualify: Q2 and Q3.
    assert set(data["period"]) == {pd.Period("2024Q2"), pd.Period("2024Q3")}
    labels = data.set_index(["cik", "cusip", "period"])["exit"]
    assert labels[(1, "B", pd.Period("2024Q2"))] == 1
    assert labels[(2, "A", pd.Period("2024Q3"))] == 1
    assert labels[(1, "A", pd.Period("2024Q3"))] == 0
    # Fund 3 stops filing after Q3, so its Q3 outcomes are unobserved.
    assert (3, "B", pd.Period("2024Q3")) not in labels.index
    assert data[list(EXIT_FEATURES)].notna().all().all()


def test_exit_features_use_only_past_information() -> None:
    data = exit_dataset(_synthetic_panel()).set_index(["cik", "cusip", "period"])
    # Fund 3 added C at Q2, so it is new with tenure 1 at Q2.
    row = data.loc[(3, "C", pd.Period("2024Q2"))]
    assert row["is_new"] == 1 and row["tenure"] == 1
    # Fund 1 held A in Q1..Q3: tenure 3 at Q3.
    assert data.loc[(1, "A", pd.Period("2024Q3")), "tenure"] == 3
    # Fund 1's turnover entering Q3: exited B of {A, B} -> 0.5.
    assert data.loc[(1, "A", pd.Period("2024Q3")), "fund_turnover_prev"] == 0.5


def test_breadth_dataset_target_and_features() -> None:
    panel = _synthetic_panel()
    data = breadth_dataset(panel)
    assert list(data.columns) == [
        "cusip",
        "period",
        *BREADTH_FEATURES,
        "breadth_change_bps",
    ]
    row = data.set_index(["cusip", "period"]).loc[("A", pd.Period("2024Q3"))]
    # Panel at Q3 is funds {1, 2}; A held by 2 at Q3 and by 1 at Q4.
    assert row["breadth_change_bps"] == pytest.approx(1e4 * (1 - 2) / 2)


def test_time_split_orders_quarters_without_overlap() -> None:
    frame = pd.DataFrame(
        {"period": pd.period_range("2024Q1", periods=5, freq="Q"), "y": range(5)}
    )
    train, validation, test = time_split(frame)
    assert train["period"].max() < validation["period"].min()
    assert validation["period"].max() < test["period"].min()
    assert len(train) + len(validation) + len(test) == len(frame)
    with pytest.raises(ValueError):
        time_split(frame.head(2))
