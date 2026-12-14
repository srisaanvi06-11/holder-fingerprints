"""Download SEC Form 13F Data Sets and build the processed holdings panel.

Usage (from the repository root)::

    SEC_USER_AGENT="Your Name your.email@example.edu" \
        uv run python scripts/build_13f_panel.py --quarters 8

The SEC's fair-access policy requires automated requests to declare a
User-Agent that identifies the requester with a contact email, and limits
request rates. This script sends one request per second at most.

Outputs (``data/processed/13f/`` by default) are described in
``data/README.md`` and ``docs/DATASET_CARD.md``. Raw archives are cached in
``data/local/sec-13f/`` (git-ignored) and their SHA-256 digests are recorded
in ``manifest.json`` so a rebuild can be checked against the same inputs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

from dsm_project.data.thirteenf import (
    PROCESSED_FILES,
    aggregate_positions,
    fund_quarter_table,
    panel_breadth,
    read_13f_tables,
    sample_funds,
    select_holdings_filings,
    select_universe,
    stock_quarter_table,
)

ROOT = Path(__file__).resolve().parents[1]
LISTING_URL = "https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets"
ARCHIVE_PATTERN = re.compile(
    r'href="(?P<path>[^"]*?(?P<start>\d{2}[a-z]{3}\d{4})-(?P<end>\d{2}[a-z]{3}\d{4})'
    r'_form13f\.zip)"',
    re.IGNORECASE,
)
FIRST_WINDOW = dt.date(2024, 3, 1)  # SEC switched to filing windows in March 2024


def _request(url: str, user_agent: str) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": user_agent, "Accept-Encoding": "identity"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        payload = response.read()
    time.sleep(1.0)
    return payload


def list_archives(user_agent: str) -> list[tuple[dt.date, str]]:
    """Return (window start, absolute URL) for windowed 13F archives."""

    html = _request(LISTING_URL, user_agent).decode("utf-8", errors="replace")
    found: dict[dt.date, str] = {}
    for match in ARCHIVE_PATTERN.finditer(html):
        start = dt.datetime.strptime(match["start"].lower(), "%d%b%Y").date()
        if start < FIRST_WINDOW:
            continue
        path = match["path"]
        url = path if path.startswith("http") else f"https://www.sec.gov{path}"
        found[start] = url
    return sorted(found.items())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quarters", type=int, default=8)
    parser.add_argument("--n-stocks", type=int, default=800)
    parser.add_argument("--n-funds", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=438)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/local/sec-13f")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/13f")
    args = parser.parse_args(argv)

    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in user_agent:
        print(
            "Set SEC_USER_AGENT to 'Name email@domain' (SEC policy).", file=sys.stderr
        )
        return 2

    archives = list_archives(user_agent)[-args.quarters :]
    if len(archives) < 3:
        print(f"Found only {len(archives)} archives; need at least 3.", file=sys.stderr)
        return 1
    args.cache.mkdir(parents=True, exist_ok=True)

    # Stream one quarter at a time: the universe and fund sample are fixed from
    # the first (earliest) quarter, so later quarters can be reduced at once.
    sources = []
    universe = sample = None
    first = previous = None
    stock_frames, breadth_frames, fund_frames = [], [], []
    position_frames, securities_frames, managers = [], [], []
    for start, url in archives:
        target = args.cache / url.rsplit("/", 1)[-1]
        if not target.exists():
            print(f"downloading {url}", flush=True)
            target.write_bytes(_request(url, user_agent))
        tables = read_13f_tables(target)
        filings = select_holdings_filings(tables["submission"], tables["coverpage"])
        # Each window holds the on-time filings for exactly one quarter: keep
        # the modal reporting period and discard stragglers for older quarters.
        quarter = filings["period"].mode().iloc[0]
        filings = filings[filings["period"] == quarter]
        positions, securities = aggregate_positions(tables["infotable"], filings)
        print(
            f"{target.name}: quarter {quarter}, {len(filings):,} filers, "
            f"{len(positions):,} positions",
            flush=True,
        )
        stocks_q = stock_quarter_table(positions)
        funds_q = fund_quarter_table(positions)
        if universe is None:
            first = quarter
            universe = select_universe(stocks_q, period=quarter, n_stocks=args.n_stocks)
            sample = sample_funds(
                funds_q, period=quarter, n_funds=args.n_funds, random_state=args.seed
            )
        in_universe = positions["cusip"].isin(universe)
        stock_frames.append(stocks_q[stocks_q["cusip"].isin(universe)])
        fund_frames.append(funds_q[funds_q["cik"].isin(sample)])
        current = positions.loc[in_universe, ["cik", "period", "cusip"]]
        if previous is not None:
            breadth_frames.append(panel_breadth(pd.concat([previous, current])))
        previous = current
        position_frames.append(positions[in_universe & positions["cik"].isin(sample)])
        securities_frames.append(securities[securities["cusip"].isin(universe)])
        managers.append(
            filings.loc[filings["cik"].isin(sample), ["cik", "manager_name"]]
        )
        sources.append(
            {
                "url": url,
                "file": target.name,
                "window_start": start.isoformat(),
                "quarter": str(quarter),
                "bytes": target.stat().st_size,
                "sha256": _sha256(target),
                "filers": int(len(filings)),
                "positions": int(len(positions)),
            }
        )
        del tables, positions

    stock_quarters = pd.concat(stock_frames, ignore_index=True).merge(
        pd.concat(breadth_frames, ignore_index=True),
        on=["cusip", "period"],
        how="left",
    )
    positions = pd.concat(position_frames, ignore_index=True)
    fund_quarters = pd.concat(fund_frames, ignore_index=True)
    funds = pd.concat(managers).drop_duplicates("cik", keep="last").sort_values("cik")
    securities = (
        pd.concat(securities_frames)
        .drop_duplicates("cusip", keep="last")
        .sort_values("cusip")
    )

    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {
        "positions": positions,
        "stock_quarters": stock_quarters,
        "fund_quarters": fund_quarters,
        "funds": funds,
        "securities": securities,
    }
    for key, frame in outputs.items():
        frame = frame.copy()
        if "period" in frame:
            frame["period"] = frame["period"].astype(str)
        frame.to_csv(args.output / PROCESSED_FILES[key], index=False)

    manifest = {
        "built_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "listing_url": LISTING_URL,
        "license": "U.S. government work, public domain",
        "parameters": {
            "quarters": args.quarters,
            "n_stocks": args.n_stocks,
            "n_funds": args.n_funds,
            "seed": args.seed,
            "universe_reference_quarter": str(first),
            "fund_sample_reference_quarter": str(first),
            "filing_deadline_days": 45,
        },
        "sources": sources,
        "rows": {key: int(len(frame)) for key, frame in outputs.items()},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["rows"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
