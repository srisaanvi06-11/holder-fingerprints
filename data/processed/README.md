# Processed SEC 13F panel

Built by `scripts/build_13f_panel.py` from the SEC Form 13F Data Sets
(public domain). Rebuild with:

```bash
SEC_USER_AGENT="Your Name your.email@example.edu" \
    uv run python scripts/build_13f_panel.py --quarters 8
```

or run the **Build 13F data panel** workflow in GitHub Actions.

| File | One row is | Columns |
| --- | --- | --- |
| `positions.csv.gz` | a sampled fund's long position in a universe stock in one quarter | `cik`, `period`, `cusip`, `value` (USD), `shares` |
| `stock_quarters.csv.gz` | a universe stock in one quarter, counted over **all** filers | `n_holders`, `total_value`, `total_shares`, `n_panel_t`, `n_panel_next`, `panel_size` |
| `fund_quarters.csv.gz` | a sampled fund in one quarter (full portfolio, all CUSIPs) | `n_positions`, `total_value` |
| `funds.csv.gz` | a sampled fund | `cik`, `manager_name` |
| `securities.csv.gz` | a universe stock | `cusip`, `issuer_name`, `title_of_class` |
| `manifest.json` | the build | source URLs, SHA-256 digests, parameters, row counts |

Sampling (fixed in the first quarter, 2024Q4, so later outcomes cannot
influence it):

- **Universe:** the 800 CUSIPs with the most holders in 2024Q4.
- **Funds:** 1,000 filers drawn at random (seed 438) from those with 20 to
  2,000 positions in 2024Q4.

Load the panel with `dsm_project.data.thirteenf.load_processed_panel`.
