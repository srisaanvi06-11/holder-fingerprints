# Data boundary

`data/local/` is ignored by Git and is the default location for student-supplied
files. Do not weaken this rule to make a notebook convenient.

The untouched template uses the Wine Recognition dataset packaged with
scikit-learn. The original data are credited to the UCI Machine Learning
Repository and described in scikit-learn's dataset documentation. The template
loads them without network access; it does not redistribute a second raw copy.

`data/fixtures/` is reserved for small, public, CI-safe records. A project fixture
must preserve the relevant schema and failure cases without exposing private or
restricted observations. Document whether a fixture is sampled, deidentified,
aggregated, or constructed.

Every project must complete `docs/DATASET_CARD.md` and provide a repeatable
ingestion or authorized-access procedure.

## Project data: SEC Form 13F

This project's data are the SEC Form 13F Data Sets, which are U.S.
government works in the public domain. A compact processed panel (about
12 MB) is committed under [`processed/13f/`](processed/README.md) so every
notebook and test runs offline from a fresh clone. Raw archives (about 90 MB
per quarter) are downloaded to `data/local/sec-13f/` (ignored) by
`scripts/build_13f_panel.py`. The constructed test fixture is in
[`fixtures/13f_mini/`](fixtures/13f_mini/README.md).
