# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Fixed

- `read-summarize --bootstrap`: the F1 and flip-rate confidence intervals now resample
  whole instances (`instance_id`) instead of individual rows, so they no longer
  understate uncertainty when verdict flips cluster by instance.

## [0.1.0a1] - 2026-07-02

### Added

- Initial public release: perturbation engine (clause erasure/masking +
  format perturbations), multi-provider judge client, PIR/CSR/ASR/CCR/PC-CSR
  metric library with confidence intervals, failure-mode classifier
  (Prior-Based / Policy-Degraded / Confused / Faithful), offline test suite,
  and a paper-reproduction driver.
- `scripts/fetch_data.py`: fetches PolyGuard from HuggingFace, converts it
  to the READ schema and derives per-domain clause maps locally.
- pip-installable as `read-toolkit` with `read-benchmark`,
  `read-failure-mode`, `read-summarize` and `read-ingest` console commands.
