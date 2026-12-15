"""SEC Form 13F ingestion, panel construction, and leakage-safe task datasets.

The functions in this module turn the SEC's public Form 13F Data Sets into the
three analysis tables used by the project:

* a fund x stock x quarter position panel;
* a stock x quarter ownership table computed from *all* filers; and
* supervised datasets for position exits and ownership-breadth changes.

Every function is pure (no network, no global state) so it can be tested on the
constructed fixture in ``data/fixtures/13f_mini``. Network retrieval lives in
``scripts/build_13f_panel.py``.

Conventions
-----------
* A **quarter** is a :class:`pandas.Period` with quarterly frequency, stored in
  files as text such as ``"2025Q1"``.
* A **fund** is a filing entity identified by its SEC CIK.
* A **stock** is a security identified by its nine-character CUSIP.
* The **information boundary** for quarter ``t`` is the 13F filing deadline,
  45 days after quarter end. Filings submitted later are ignored.
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FILING_DEADLINE_DAYS = 45
"""Days after quarter end by which a Form 13F holdings report is due."""

SUBMISSION_COLUMNS = (
    "ACCESSION_NUMBER",
    "FILING_DATE",
    "SUBMISSIONTYPE",
    "CIK",
    "PERIODOFREPORT",
)
COVERPAGE_COLUMNS = ("ACCESSION_NUMBER", "REPORTTYPE", "FILINGMANAGER_NAME")
INFOTABLE_COLUMNS = (
    "ACCESSION_NUMBER",
    "NAMEOFISSUER",
    "TITLEOFCLASS",
    "CUSIP",
    "VALUE",
    "SSHPRNAMT",
    "SSHPRNAMTTYPE",
    "PUTCALL",
)
SEC_DATE_FORMAT = "%d-%b-%Y"


# ---------------------------------------------------------------------------
# Raw SEC tables
# ---------------------------------------------------------------------------


def _read_tsv(handle: object, columns: Iterable[str], name: str) -> pd.DataFrame:
    frame = pd.read_csv(
        handle,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        quoting=3,  # csv.QUOTE_NONE: SEC files are unquoted tab-separated text
        on_bad_lines="skip",
    )
    frame.columns = [column.strip().upper() for column in frame.columns]
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    return frame.loc[:, list(columns)]


def read_13f_tables(source: str | Path) -> dict[str, pd.DataFrame]:
    """Read the SUBMISSION, COVERPAGE, and INFOTABLE tables of one data set.

    Parameters
    ----------
    source
        Either an SEC ``*_form13f.zip`` archive or a directory containing the
        extracted ``SUBMISSION.tsv``, ``COVERPAGE.tsv``, and ``INFOTABLE.tsv``.

    Returns
    -------
    dict
        Keys ``"submission"``, ``"coverpage"``, and ``"infotable"``. All values
        are text; typing happens in :func:`select_holdings_filings` and
        :func:`aggregate_positions`.

    Raises
    ------
    FileNotFoundError
        If ``source`` or a required table does not exist.
    ValueError
        If a table lacks a required column.
    """

    path = Path(source)
    specs = {
        "submission": ("SUBMISSION.tsv", SUBMISSION_COLUMNS),
        "coverpage": ("COVERPAGE.tsv", COVERPAGE_COLUMNS),
        "infotable": ("INFOTABLE.tsv", INFOTABLE_COLUMNS),
    }
    tables: dict[str, pd.DataFrame] = {}
    if path.is_dir():
        for key, (filename, columns) in specs.items():
            file_path = path / filename
            if not file_path.exists():
                raise FileNotFoundError(file_path)
            tables[key] = _read_tsv(file_path, columns, filename)
        return tables
    if not path.exists():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(path) as archive:
        members = {Path(name).name.upper(): name for name in archive.namelist()}
        for key, (filename, columns) in specs.items():
            member = members.get(filename.upper())
            if member is None:
                raise FileNotFoundError(f"{filename} not found in {path.name}")
            with archive.open(member) as handle:
                tables[key] = _read_tsv(handle, columns, filename)
    return tables


def select_holdings_filings(
    submission: pd.DataFrame,
    coverpage: pd.DataFrame,
    *,
    deadline_days: int = FILING_DEADLINE_DAYS,
) -> pd.DataFrame:
    """Choose one on-time original holdings report per fund and quarter.

    Rules
    -----
    1. Keep original ``13F-HR`` submissions whose cover page says
       ``13F HOLDINGS REPORT``. Notice reports, combination reports, and
       amendments are dropped: amendments may restate *or* add holdings, and
       the data sets do not let us apply them without ambiguity.
    2. Keep filings submitted on or before ``period end + deadline_days``.
       Later filings were not public at prediction time (information boundary).
    3. If a fund filed more than one qualifying report for a quarter, keep the
       latest one (ties broken by accession number).

    Returns
    -------
    pandas.DataFrame
        Columns ``accession``, ``cik``, ``period``, ``filing_date``, and
        ``manager_name``; one row per (cik, period).
    """

    if deadline_days < 0:
        raise ValueError("deadline_days must be nonnegative")
    sub = submission.copy()
    sub = sub[sub["SUBMISSIONTYPE"].str.strip().str.upper() == "13F-HR"]
    cover = coverpage.copy()
    cover["REPORTTYPE"] = cover["REPORTTYPE"].fillna("").str.strip().str.upper()
    holdings = cover[cover["REPORTTYPE"] == "13F HOLDINGS REPORT"]
    merged = sub.merge(holdings, on="ACCESSION_NUMBER", how="inner")
    if merged.empty:
        return pd.DataFrame(
            columns=["accession", "cik", "period", "filing_date", "manager_name"]
        )
    filing_date = pd.to_datetime(merged["FILING_DATE"], format=SEC_DATE_FORMAT)
    period_end = pd.to_datetime(merged["PERIODOFREPORT"], format=SEC_DATE_FORMAT)
    frame = pd.DataFrame(
        {
            "accession": merged["ACCESSION_NUMBER"].str.strip(),
            "cik": merged["CIK"].astype(int),
            "period": period_end.dt.to_period("Q"),
            "period_end": period_end,
            "filing_date": filing_date,
            "manager_name": merged["FILINGMANAGER_NAME"].fillna("").str.strip(),
        }
    )
    # Keep only true calendar quarter ends; anything else is a filer error.
    frame = frame[frame["period_end"] == frame["period"].dt.end_time.dt.normalize()]
    deadline = frame["period_end"] + pd.Timedelta(days=deadline_days)
    frame = frame[frame["filing_date"] <= deadline]
    frame = frame.sort_values(["cik", "period", "filing_date", "accession"])
    frame = frame.drop_duplicates(["cik", "period"], keep="last")
    return frame.drop(columns="period_end").reset_index(drop=True)


def aggregate_positions(
    infotable: pd.DataFrame, filings: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate reported lines into long-equity positions.

    Only share positions (``SSHPRNAMTTYPE == "SH"``) without a put/call flag
    are kept. One position can span several lines (for example, different
    investment-discretion categories), so lines are summed per
    (cik, period, cusip).

    Parameters
    ----------
    infotable
        Raw INFOTABLE text table from :func:`read_13f_tables`.
    filings
        Output of :func:`select_holdings_filings`.

    Returns
    -------
    positions
        Columns ``cik``, ``period``, ``cusip``, ``value`` (US dollars), and
        ``shares``. Values are reported in whole dollars for filings since the
        SEC's 2023 format change, which covers every quarter this project uses.
    securities
        Columns ``cusip``, ``issuer_name``, ``title_of_class``: the most
        frequent reported description of each CUSIP.
    """

    lines = infotable.merge(
        filings[["accession", "cik", "period"]],
        left_on="ACCESSION_NUMBER",
        right_on="accession",
        how="inner",
    )
    share_type = lines["SSHPRNAMTTYPE"].fillna("").str.strip().str.upper()
    put_call = lines["PUTCALL"].fillna("").str.strip()
    lines = lines[(share_type == "SH") & (put_call == "")]
    cusip = lines["CUSIP"].fillna("").str.strip().str.upper()
    value = pd.to_numeric(lines["VALUE"], errors="coerce")
    shares = pd.to_numeric(lines["SSHPRNAMT"], errors="coerce")
    valid = (cusip.str.len() == 9) & (value > 0) & (shares > 0)
    clean = pd.DataFrame(
        {
            "cik": lines["cik"].to_numpy(),
            "period": lines["period"].to_numpy(),
            "cusip": cusip.to_numpy(),
            "value": value.to_numpy(dtype=float),
            "shares": shares.to_numpy(dtype=float),
            "issuer_name": lines["NAMEOFISSUER"].fillna("").str.strip().to_numpy(),
            "title_of_class": lines["TITLEOFCLASS"].fillna("").str.strip().to_numpy(),
        }
    )[valid.to_numpy()]
    positions = (
        clean.groupby(["cik", "period", "cusip"], as_index=False, observed=True)[
            ["value", "shares"]
        ]
        .sum()
        .sort_values(["period", "cik", "cusip"])
        .reset_index(drop=True)
    )
    securities = (
        clean.groupby(["cusip", "issuer_name", "title_of_class"], observed=True)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["cusip", "count"], ascending=[True, False])
        .drop_duplicates("cusip")
        .drop(columns="count")
        .reset_index(drop=True)
    )
    return positions, securities


# ---------------------------------------------------------------------------
# Panel construction
# ---------------------------------------------------------------------------


def stock_quarter_table(positions: pd.DataFrame) -> pd.DataFrame:
    """Summarize ownership of every stock in every quarter.

    Returns columns ``cusip``, ``period``, ``n_holders``, ``total_value``, and
    ``total_shares`` computed over all filers present in ``positions``.
    """

    return (
        positions.groupby(["cusip", "period"], observed=True)
        .agg(
            n_holders=("cik", "nunique"),
            total_value=("value", "sum"),
            total_shares=("shares", "sum"),
        )
        .reset_index()
    )


def panel_breadth(positions: pd.DataFrame) -> pd.DataFrame:
    """Count holders among funds that file in two consecutive quarters.

    For each quarter ``t`` with a following quarter ``t + 1`` in the data, the
    *constant panel* ``P(t)`` is the set of funds filing in both quarters. The
    returned table has one row per (cusip, period ``t``) with

    * ``n_panel_t``: panel funds holding the stock at ``t``;
    * ``n_panel_next``: panel funds holding it at ``t + 1``; and
    * ``panel_size``: ``|P(t)|``.

    Restricting both counts to the same funds removes changes caused only by
    managers starting or stopping filing.
    """

    periods = sorted(positions["period"].unique())
    frames = []
    for current, following in zip(periods[:-1], periods[1:], strict=True):
        if following != current + 1:
            continue
        now = positions[positions["period"] == current]
        later = positions[positions["period"] == following]
        panel = np.intersect1d(now["cik"].unique(), later["cik"].unique())
        now_counts = now[now["cik"].isin(panel)].groupby("cusip")["cik"].nunique()
        later_counts = later[later["cik"].isin(panel)].groupby("cusip")["cik"].nunique()
        counts = pd.concat(
            [now_counts.rename("n_panel_t"), later_counts.rename("n_panel_next")],
            axis=1,
        ).fillna(0)
        counts["period"] = current
        counts["panel_size"] = len(panel)
        frames.append(counts.rename_axis("cusip").reset_index())
    columns = ["cusip", "period", "n_panel_t", "n_panel_next", "panel_size"]
    if not frames:
        return pd.DataFrame(columns=columns)
    result = pd.concat(frames, ignore_index=True)[columns]
    result[["n_panel_t", "n_panel_next"]] = result[
        ["n_panel_t", "n_panel_next"]
    ].astype(int)
    return result


def fund_quarter_table(positions: pd.DataFrame) -> pd.DataFrame:
    """Return each fund's position count and reported value per quarter."""

    return (
        positions.groupby(["cik", "period"], observed=True)
        .agg(n_positions=("cusip", "nunique"), total_value=("value", "sum"))
        .reset_index()
    )


def select_universe(
    stock_quarters: pd.DataFrame, *, period: pd.Period, n_stocks: int
) -> np.ndarray:
    """Pick the ``n_stocks`` most widely held CUSIPs in one reference quarter.

    The universe is fixed from a single early quarter so that later survival
    does not influence membership (no look-ahead in sample selection).
    """

    if n_stocks <= 0:
        raise ValueError("n_stocks must be positive")
    reference = stock_quarters[stock_quarters["period"] == period]
    ranked = reference.sort_values(["n_holders", "cusip"], ascending=[False, True])
    return ranked["cusip"].head(n_stocks).to_numpy()


def sample_funds(
    fund_quarters: pd.DataFrame,
    *,
    period: pd.Period,
    n_funds: int,
    min_positions: int = 20,
    max_positions: int = 2_000,
    random_state: int = 0,
) -> np.ndarray:
    """Draw a reproducible random sample of active funds in a reference quarter.

    Funds with fewer than ``min_positions`` holdings carry little behavioral
    signal; funds above ``max_positions`` are mostly index-replication books
    whose size would dominate the sample. The sample is not conditioned on
    future filing, so funds that later stop filing remain (their outcomes are
    treated as unobserved, not as exits).
    """

    if n_funds <= 0:
        raise ValueError("n_funds must be positive")
    if min_positions < 1 or max_positions < min_positions:
        raise ValueError("require 1 <= min_positions <= max_positions")
    eligible = fund_quarters[
        (fund_quarters["period"] == period)
        & fund_quarters["n_positions"].between(min_positions, max_positions)
    ]["cik"].sort_values()
    rng = np.random.default_rng(random_state)
    count = min(n_funds, len(eligible))
    return np.sort(rng.choice(eligible.to_numpy(), size=count, replace=False))


# ---------------------------------------------------------------------------
# Processed panel and analysis views
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HoldingsPanel:
    """Processed 13F panel used by the notebooks.

    Attributes
    ----------
    positions
        Sampled funds' positions in universe stocks: ``cik``, ``period``,
        ``cusip``, ``value``, ``shares``.
    stock_quarters
        All-filer ownership of universe stocks: ``n_holders``, ``total_value``,
        ``total_shares``, ``n_panel_t``, ``n_panel_next``, ``panel_size``.
    fund_quarters
        Sampled funds' full-portfolio size per quarter (all CUSIPs).
    funds
        ``cik`` and ``manager_name`` for sampled funds.
    securities
        ``cusip``, ``issuer_name``, ``title_of_class`` for universe stocks.
    """

    positions: pd.DataFrame
    stock_quarters: pd.DataFrame
    fund_quarters: pd.DataFrame
    funds: pd.DataFrame
    securities: pd.DataFrame

    @property
    def periods(self) -> list[pd.Period]:
        """Sorted quarters covered by the position panel."""

        return sorted(self.positions["period"].unique())


PROCESSED_FILES = {
    "positions": "positions.csv.gz",
    "stock_quarters": "stock_quarters.csv.gz",
    "fund_quarters": "fund_quarters.csv.gz",
    "funds": "funds.csv.gz",
    "securities": "securities.csv.gz",
}


def _to_period(series: pd.Series) -> pd.Series:
    return pd.PeriodIndex(series.astype(str), freq="Q").to_series(index=series.index)


def load_processed_panel(directory: str | Path) -> HoldingsPanel:
    """Load the processed panel written by ``scripts/build_13f_panel.py``.

    Raises
    ------
    FileNotFoundError
        If any processed file is missing.
    ValueError
        If duplicate keys or nonpositive values are present.
    """

    root = Path(directory)
    frames: dict[str, pd.DataFrame] = {}
    for key, filename in PROCESSED_FILES.items():
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, dtype={"cusip": str})
        if "period" in frame:
            frame["period"] = _to_period(frame["period"])
        frames[key] = frame
    positions = frames["positions"]
    if positions.duplicated(["cik", "period", "cusip"]).any():
        raise ValueError("positions contain duplicate (cik, period, cusip) keys")
    if (positions[["value", "shares"]] <= 0).to_numpy().any():
        raise ValueError("positions must have positive value and shares")
    return HoldingsPanel(**frames)


def portfolio_weights(
    positions: pd.DataFrame,
    period: pd.Period,
    *,
    ciks: np.ndarray | None = None,
    cusips: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the fund x stock portfolio-weight matrix for one quarter.

    Entry ``W[i, j]`` is fund ``i``'s market value in stock ``j`` divided by the
    fund's total value across the given stocks, so every nonempty row sums to
    one.

    Returns
    -------
    weights, ciks, cusips
        Dense matrix and its row and column labels.
    """

    quarter = positions[positions["period"] == period]
    if ciks is None:
        ciks = np.sort(quarter["cik"].unique())
    if cusips is None:
        cusips = np.sort(quarter["cusip"].unique())
    quarter = quarter[quarter["cik"].isin(ciks) & quarter["cusip"].isin(cusips)]
    row = pd.Index(ciks).get_indexer(quarter["cik"])
    column = pd.Index(cusips).get_indexer(quarter["cusip"])
    matrix = np.zeros((len(ciks), len(cusips)))
    np.add.at(matrix, (row, column), quarter["value"].to_numpy(dtype=float))
    totals = matrix.sum(axis=1, keepdims=True)
    np.divide(matrix, totals, out=matrix, where=totals > 0)
    return matrix, np.asarray(ciks), np.asarray(cusips)


EXIT_FEATURES = (
    "log_value",
    "weight",
    "weight_rank_pct",
    "log_fund_positions",
    "log_fund_value",
    "fund_turnover_prev",
    "tenure",
    "is_new",
    "log_share_change_prev",
    "log_stock_holders",
    "stock_breadth_change_prev",
    "stock_value_momentum",
)


def _stock_features(panel: HoldingsPanel) -> pd.DataFrame:
    stocks = panel.stock_quarters.sort_values(["cusip", "period"]).copy()
    stocks["breadth_change"] = (stocks["n_panel_next"] - stocks["n_panel_t"]) / (
        stocks["panel_size"].where(stocks["panel_size"] > 0)
    )
    grouped = stocks.groupby("cusip")
    previous_period = grouped["period"].shift(1)
    consecutive = previous_period == stocks["period"] - 1
    # breadth change from t-1 to t is the previous row's forward change: it is
    # fully observed at time t.
    stocks["stock_breadth_change_prev"] = (
        grouped["breadth_change"].shift(1).where(consecutive)
    )
    stocks["stock_value_momentum"] = np.log(
        stocks["total_value"] / grouped["total_value"].shift(1)
    ).where(consecutive)
    stocks["stock_share_momentum"] = np.log(
        stocks["total_shares"] / grouped["total_shares"].shift(1)
    ).where(consecutive)
    stocks["log_stock_holders"] = np.log(stocks["n_holders"])
    stocks["log_stock_value"] = np.log(stocks["total_value"])
    return stocks


def _exit_feature_table(panel: HoldingsPanel) -> pd.DataFrame:
    """Every position with its quarter-``t`` features and next-quarter shares.

    Shared by :func:`exit_dataset` (labeled history) and
    :func:`exit_scoring_frame` (unlabeled positions to score).
    """

    positions = panel.positions.copy()
    key = ["cik", "cusip"]

    totals = positions.groupby(["cik", "period"])["value"].transform("sum")
    positions["weight"] = positions["value"] / totals
    positions["weight_rank_pct"] = positions.groupby(["cik", "period"])["weight"].rank(
        pct=True
    )
    positions["log_value"] = np.log(positions["value"])

    held = positions[["cik", "period", "cusip", "shares"]]
    previous = held.assign(period=held["period"] + 1).rename(
        columns={"shares": "shares_prev"}
    )
    following = held.assign(period=held["period"] - 1).rename(
        columns={"shares": "shares_next"}
    )
    data = positions.merge(previous, on=["cik", "period", "cusip"], how="left")
    data = data.merge(following, on=["cik", "period", "cusip"], how="left")
    data["is_new"] = data["shares_prev"].isna().astype(float)
    data["log_share_change_prev"] = np.log(data["shares"] / data["shares_prev"]).fillna(
        0.0
    )

    # Tenure: consecutive quarters held up to and including t (left-censored at
    # the first panel quarter).
    data = data.sort_values([*key, "period"])
    gap = (
        data.groupby(key)["period"]
        .diff()
        .apply(lambda value: getattr(value, "n", np.nan))
    )
    new_run = (gap != 1).astype(int)
    run_id = new_run.groupby([data["cik"], data["cusip"]]).cumsum()
    data["tenure"] = data.groupby([*key, run_id]).cumcount() + 1.0

    # Fund-level history: share of last quarter's positions that were exited.
    prev_positions = held.assign(period=held["period"] + 1)
    prev_positions = prev_positions.merge(
        held[["cik", "period", "cusip"]].assign(still=True),
        on=["cik", "period", "cusip"],
        how="left",
    )
    turnover = (
        prev_positions.assign(exited=prev_positions["still"].isna())
        .groupby(["cik", "period"])["exited"]
        .mean()
        .rename("fund_turnover_prev")
        .reset_index()
    )
    data = data.merge(turnover, on=["cik", "period"], how="left")
    fund_size = panel.fund_quarters.rename(
        columns={"n_positions": "fund_positions", "total_value": "fund_value"}
    )
    data = data.merge(fund_size, on=["cik", "period"], how="left")
    data["log_fund_positions"] = np.log(data["fund_positions"])
    data["log_fund_value"] = np.log(data["fund_value"])

    stocks = _stock_features(panel)[
        [
            "cusip",
            "period",
            "log_stock_holders",
            "stock_breadth_change_prev",
            "stock_value_momentum",
        ]
    ]
    data = data.merge(stocks, on=["cusip", "period"], how="left")

    return data


def exit_dataset(panel: HoldingsPanel) -> pd.DataFrame:
    """Create the position-exit classification table.

    One row per position (fund ``f``, stock ``s``, quarter ``t``) such that

    * ``f`` files at ``t + 1`` (otherwise the outcome is unobserved),
    * ``s`` has at least one holder among *all* filers at ``t + 1``
      (otherwise the exit is forced by a delisting, merger, or CUSIP change),
    * a previous quarter ``t - 1`` exists so that history features are defined.

    The label ``exit`` is 1 when ``f`` reports no shares of ``s`` at ``t + 1``.
    Every feature uses information available at the quarter-``t`` filing
    deadline; see :data:`EXIT_FEATURES`.
    """

    data = _exit_feature_table(panel)
    period_set = set(panel.periods)
    fund_files = panel.fund_quarters[["cik", "period"]].assign(files=True)

    # Outcome observability.
    files_next = fund_files.assign(period=fund_files["period"] - 1).rename(
        columns={"files": "fund_files_next"}
    )
    data = data.merge(files_next, on=["cik", "period"], how="left")
    alive_next = panel.stock_quarters[panel.stock_quarters["n_holders"] > 0][
        ["cusip", "period"]
    ].assign(stock_alive_next=True)
    alive_next = alive_next.assign(period=alive_next["period"] - 1)
    data = data.merge(alive_next, on=["cusip", "period"], how="left")
    has_previous = data["period"].map(lambda p: (p - 1) in period_set)
    has_next = data["period"].map(lambda p: (p + 1) in period_set)
    keep = (
        has_previous
        & has_next
        & data["fund_files_next"].fillna(False).astype(bool)
        & data["stock_alive_next"].fillna(False).astype(bool)
    )
    data = data[keep].copy()
    data["exit"] = data["shares_next"].isna().astype(int)
    columns = ["cik", "cusip", "period", *EXIT_FEATURES, "exit"]
    data = data[columns].dropna().sort_values(["period", "cik", "cusip"])
    return data.reset_index(drop=True)


def exit_feature_frame(panel: HoldingsPanel) -> pd.DataFrame:
    """Every position with complete exit features, labeled or not.

    The production view of :func:`exit_dataset`: the same
    :data:`EXIT_FEATURES`, computed from information available at the
    quarter-``t`` filing deadline, but without requiring the quarter ``t + 1``
    filing that defines the label. It therefore includes the most recent
    quarter, whose exits are not yet known. Rows need a previous quarter, so
    the first panel quarter is excluded.

    Returns
    -------
    pandas.DataFrame
        Columns ``cik``, ``cusip``, ``period`` and :data:`EXIT_FEATURES`.
    """

    first = panel.periods[0]
    data = _exit_feature_table(panel)
    columns = ["cik", "cusip", "period", *EXIT_FEATURES]
    data = data.loc[data["period"] > first, columns].dropna()
    return data.sort_values(["period", "cik", "cusip"]).reset_index(drop=True)


def exit_scoring_frame(
    panel: HoldingsPanel,
    period: pd.Period | str | None = None,
    features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Positions to score in one quarter, with features but no outcome.

    Parameters
    ----------
    panel
        Processed holdings panel.
    period
        Quarter to score (``pd.Period`` or a string such as ``"2026Q3"``).
        Defaults to the latest quarter in the panel.
    features
        Precomputed :func:`exit_feature_frame` output, to avoid recomputing it
        when scoring several quarters.

    Returns
    -------
    pandas.DataFrame
        Columns ``cik``, ``cusip``, ``period`` and :data:`EXIT_FEATURES`, one row
        per position with complete features.
    """

    target = pd.Period(period, freq="Q") if period is not None else panel.periods[-1]
    if target - 1 not in set(panel.periods):
        raise ValueError(f"{target} has no previous quarter in the panel")
    frame = exit_feature_frame(panel) if features is None else features
    data = frame[frame["period"] == target].sort_values(["cik", "cusip"])
    return data.reset_index(drop=True)


BREADTH_FEATURES = (
    "log_stock_holders",
    "log_stock_value",
    "log_value_per_holder",
    "stock_breadth_change_prev",
    "stock_value_momentum",
    "stock_share_momentum",
)


def breadth_dataset(panel: HoldingsPanel) -> pd.DataFrame:
    """Create the ownership-breadth regression table.

    One row per (stock ``s``, quarter ``t``) with a following quarter and a
    defined previous-quarter history. The target is

    .. math::

        \\Delta b_{s,t} = 10^4 \\cdot
        \\frac{N_{t+1}(s) - N_t(s)}{|P(t)|},

    the change in the share of constant-panel funds holding ``s``, in basis
    points of the panel. Features (:data:`BREADTH_FEATURES`) are observable at
    the quarter-``t`` filing deadline.
    """

    stocks = _stock_features(panel)
    stocks["log_value_per_holder"] = np.log(stocks["total_value"] / stocks["n_holders"])
    stocks["breadth_change_bps"] = 1e4 * stocks["breadth_change"]
    columns = ["cusip", "period", *BREADTH_FEATURES, "breadth_change_bps"]
    data = stocks[columns].replace([np.inf, -np.inf], np.nan).dropna()
    return data.sort_values(["period", "cusip"]).reset_index(drop=True)


def time_split(
    frame: pd.DataFrame,
    *,
    validation_periods: int = 1,
    test_periods: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows by quarter: earliest for training, then validation, then test.

    No quarter appears in more than one partition, so every evaluation row is
    later in time than every training row.
    """

    if validation_periods < 1 or test_periods < 1:
        raise ValueError("validation_periods and test_periods must be >= 1")
    periods = sorted(frame["period"].unique())
    if len(periods) < validation_periods + test_periods + 1:
        raise ValueError("not enough quarters for the requested split")
    test = periods[-test_periods:]
    validation = periods[-(test_periods + validation_periods) : -test_periods]
    train = periods[: -(test_periods + validation_periods)]
    return (
        frame[frame["period"].isin(train)],
        frame[frame["period"].isin(validation)],
        frame[frame["period"].isin(test)],
    )
