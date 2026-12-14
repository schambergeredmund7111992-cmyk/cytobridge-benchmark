# S1-S4 Data: frozen-prediction evaluation replay

This package is supplied as four archives:

- **S1 Data** (this archive): scorer and calibration code, benchmark targets, metadata, outputs, provenance and checksums.
- **S2 Data**: sci-Plex prediction arrays and metadata for CytoBridge full and trained arbitrary-code (five seeds).
- **S3 Data**: sci-Plex prediction arrays and metadata for chemCPA, biolord, ridge and context-mean.
- **S4 Data**: Tahoe prediction arrays and metadata for CytoBridge full, random-token, ridge and context-mean.

The archives contain disjoint paths. Extract **all four** into the same empty directory; the combined folder then contains `benchmark/`, `predictions/`, `code/`, `outputs/`, `provenance/` and the other files listed below.

## Run in a fresh directory

1. Extract S1 Data, S2 Data, S3 Data and S4 Data into one folder. Use Python 3.10+.
2. Install `python -m pip install -r requirements.txt` (numpy, pandas, scipy, matplotlib).
3. From the combined folder run `python run_all.py --out replayed`.

The entry point verifies the combined `CHECKSUMS.sha256`, runs seven scorer property tests and two independent-item reference rejection checks, checks every sci-Plex model against independent plate-item targets and every Tahoe arm against its independent targets, replays all scores/correlations and the 2,000-draw target-label permutation calibration with fixed cross-plate queries, and writes `replayed/verification.json`. It compares final means, intervals, p values and full per-seed/per-drug/per-item numeric outputs with frozen reference CSVs at tolerance 1e-12. A PASS does not demonstrate model training or biological replication.

## Files

- `benchmark/sciplex` and `benchmark/tahoe`: independent targets, gene order, panels, split/cohort/exclusion and vehicle records. sci-Plex additionally has independent 144-item truth and count-mean references.
- `predictions/`: in S2-S4 Data, 22 sci-Plex and 12 Tahoe NPZs with metadata. Four sci-Plex neural arms and two Tahoe neural arms have five seeds; ridge/contextmean are single fits.
- `code/`: corrected scorer, matched correlation and cross-plate calibration code.
- `outputs/{sciplex,tahoe}/final_*`: authoritative final six/four-model scoring results; earlier `main_*` files are historical checkpoints, not the final reference.
- `compound_mapping.csv`: 159 IDs -> 158 structure groups; no structure crosses splits.
- `protocol_final.md` and `model_table.csv`: authoritative completed protocol, 10 model/protocol rows. Legacy `protocol_frozen.json` files are immutable dated source records.
- `provenance/`: server comparison for all 68 prediction/metadata files; independent-truth rebuild source and report; training result records and descriptor manifests; cache registry/hash audit.
- `training_adapters/`: training/export source for inspection only; not a full training release.
- `CHECKSUMS.sha256`: combined checksums for all files in S1-S4 Data. `CHECKSUMS_part*.sha256` in S2-S4 verify each prediction archive independently.

Limitations: filtered-original HVGs, one drug split, conditional query-score bootstrap, within-block exchangeability, inherited mixed-space hyperparameters and differing descriptors, no interval-coverage simulation, and plate-level repeats within one experiment. An explicit historical vehicle-minimum rule was not recovered. Every remaining limitation is stated in the manuscript; no public-archive accession or full retraining replay is claimed.

Source data: sci-Plex GEO GSE139944 and Tahoe-100M (tahoebio/Tahoe-100M). Source packages retain their own licenses. Do not interpret training source comments that describe earlier unfinished stages as the status of this completed scoring release; use `protocol_final.md` and the actual frozen outputs.

Regenerate main figures: `python code/render_main_figures.py --out rendered_figures`. The six main figures use packaged CSVs; historical retained-panel Tahoe sensitivity is explicitly separate.

The six-figure publication layout retains the supplied vector schematics in `figure_assets/`. Figures 3-6 use the corrected calibration and frozen model/correlation/external CSVs. The cross-plate label-permutation null has mean 0.5000 (SD 0.0239; 2,000 draws; seed 20260710) with repeat DDC 0.7365 and empirical p=0.0005. Fig5b uses a larger hollow blue diamond to distinguish the full-model mean from random-token. Fig1b is the first sorted plate/context block, with full matrix and identifiers exported. Install `requirements-figures.txt` to regenerate the vector PDFs, SVGs and 600-dpi TIFFs.


## Redesigned data figures (2026-12-14)

`python code/render_data_figures_v2.py --out figures_for_review` regenerates all ten figures: Fig1 and Fig2 are retained vector masters; Fig3-Fig6 and S1-S4 Figs use frozen result tables. Explanatory footer text is omitted, as requested; scope and definitions remain in the manuscript captions. Outputs include individual PNG/PDF/SVG/600-dpi LZW TIFF files and a ten-page review PDF. `figure_assets/figure_data_audit_v2.json` records the source hashes and plotted values. No model fitting or scoring functions changed in this visual revision.
