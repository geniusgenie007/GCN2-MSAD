# Changelog

## 0.1.0 — release candidate (2026-12-18)

- Prepared Phase-1 and Phase-3 source for research-code distribution; excluded deferred Phase-2 source and enterprise logs.
- Renamed Phase-1 versioned Python modules to import-safe filenames and corrected evaluation score direction and CSV field ordering.
- Preserved historical outputs and separately saved corrected Phase-1 metric recomputations.
- Updated Phase-3 evaluation wrappers and graph-path handling, fixed a training indentation error, and retained matching pretrained checkpoints.
- Ran four checkpoint evaluations on the retained graphs and saved summary reports, confusion matrices and runtime CSVs.
- Excluded raw datasets, large graph tensors, duplicated/legacy pickle files, virtual environments and large probability exports.
- Documented observed versus unverified functionality, including the unresolved historical split, label mapping and threshold provenance.

This release candidate is not a fully independently reproduced version of the published experiments. See REPRODUCIBILITY.md.
