# Constructed 13F fixture

Three tab-separated tables in the SEC Form 13F Data Sets format
(`SUBMISSION.tsv`, `COVERPAGE.tsv`, `INFOTABLE.tsv`). Every row is
**constructed** for testing; CIKs, accession numbers, and amounts are
fictional. The fixture exercises each ingestion rule:

| Case | Expected handling |
| --- | --- |
| Fund 1001 split Apple position across two lines | Summed into one position |
| Fund 1001 put option and PRN (bond) line | Dropped |
| Fund 1001 amendment `13F-HR/A` | Dropped (originals only) |
| Fund 1002 filed 20 May 2025 for Q1 | Dropped (after 45-day deadline) |
| Fund 1003 filed twice on time for Q1 | Later filing kept |
| Fund 1003 five-digit CUSIP | Dropped (invalid identifier) |
| Fund 1004 `13F-NT` notice | Dropped (no holdings) |
| Fund 1001 holds Apple in Q1 but not Q2 | Exit observed |
