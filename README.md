# CytoBridge

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21912287.svg)](https://doi.org/10.5281/zenodo.21912287)

This codebase is a validation of the CytoBridge study. It tests whether
single-cell perturbation predictors preserve held-out compound identity after conditioning on
cellular context. No historical result is accepted automatically: every analysis result comes
from a frozen split and a validated prediction artifact.

Large binary artifacts (datasets, pretrained checkpoints, experiment results) are not stored
in this repository; download links and setup steps are in [DATA_DOWNLOADS.md](DATA_DOWNLOADS.md).

## Current evaluation replay

The complete matching data/code archive is published as **Zenodo v8** at [10.5281/zenodo.25199279](https://doi.org/10.5281/zenodo.25199279). The GitHub replay files match its submitted S1 archive; the four archive checksums are recorded in `evaluation_replay/validation/submission_archive_manifest.json`.

The current code, benchmark targets, frozen results and plotting sources are in [evaluation_replay/](evaluation_replay/). The complete **S1-S4 Data** archives for the 14 December 2026 PLOS resubmission are provided in [evaluation-replay-20261214](https://github.com/schambergeredmund7111992-cmyk/cytobridge-benchmark/releases/tag/evaluation-replay-20261214). Extract all four archives into one directory and run `python run_all.py --out replayed`. This covers the human-only six-model sci-Plex evaluation and the bounded four-model Tahoe check; it requires no GPU or retraining.

This release fixes the cross-plate negative control: cross-plate queries remain fixed while candidate truth labels are permuted within target plate/context. The observed repeat score remains 0.7365162037; the corrected null mean is 0.5000056424 (2,000 permutations, seed 20260710). It also includes the regression test and updated publication plotting sources. Earlier releases retain the previous control and should not be substituted for this version.

The older workflows and release_asoc/ below retain historical protocols and results. They do not replace this version.

## Legacy training-workflow defaults

- sci-Plex at 10 uM, 24 h, A549/K562/MCF7, with at least 50 cells per drug/context.
- Canonical-SMILES drug split and Bemis-Murcko scaffold stress split, both 70/15/15 with seed
  `20260710`.
- Disjoint input-reference and truth-reference vehicle pools within context/batch.
- Training-only HVGs, response panels, normalization scales, and validation-only selection.
- Drug-macro conditional centroid accuracy as primary; pair-own Spearman@50 as secondary.
- Five final seeds: `11, 23, 42, 67, 101`; 10,000 drug-cluster bootstrap draws.

## Repository map

- [`cytobridge/`](cytobridge/): model, losses, data loaders, and gradient audit.
- [`data/`](data/): sci-Plex/Tahoe metadata selection, split freezing, bounded streaming, and targets.
- [`eval/`](eval/): metrics, statistics, baselines, artifact packaging, scoring, and multi-seed aggregation.
- [`external/`](external/): pinned official chemCPA/biolord source contract.
- [`configs/`](configs/): Hydra data and training configurations.
- [`release/`](release/): result gate and gradient-audit collector.
- [`tests/`](tests/): deterministic contracts for leakage, metrics, artifacts, controls, and selection.

## Environment and local gate

```bash
conda env create -f env/environment.yml
conda activate cytobridge
pip install -e '.[dev]'
bash scripts/run_student_smoke.sh
```

The acceptance gate is `pytest -q` followed by `ruff check .`. RDKit-dependent tests skip only
when RDKit is absent from the active shell.

## Build frozen sci-Plex inputs

```bash
python -m data.download --target sciplex --out data/raw
python -m data.prepare_sciplex_scperturb --fetch_pubchem
python -m data.preprocess --config configs/data/sciplex.yaml

for protocol in drug_disjoint_v2 scaffold_disjoint_v2; do
  python -m data.pathway_gsea \
    --protocol-dir data/processed/sciplex_accept/$protocol \
    --gmt data/raw/msigdb/h.all.v2024.1.Hs.symbols.gmt
done
```

Preprocessing is staged and published atomically. Existing outputs are never overwritten.

## Build frozen scGPT caches

The wrapper correction and official-oracle approval are already included. Choose an idle GPU and
run the portable builder in the background, passing the actual server paths:

```bash
nohup bash scripts/build_sciplex_scgpt_caches.sh \
  --gpu 0 \
  --ckpt /path/to/scgpt_ckpt \
  --scgpt-python /path/to/scgpt-env/bin/python \
  --core-python /path/to/core-env/bin/python \
  > ../scgpt_cache_build.log 2>&1 & disown
```

The script builds both protocol caches and validates checkpoint coverage, file/row hashes,
finite unit-normalized `[N,1,512]` output, and manifest row alignment. It refuses to overwrite
existing cache artifacts.

## Build the bounded Tahoe panel

```bash
python -m data.download_tahoe_metadata --out data/raw/tahoe
python -m data.select_tahoe_streaming \
  --obs-metadata data/raw/tahoe/metadata/obs_metadata.parquet \
  --sample-metadata data/raw/tahoe/metadata/sample_metadata.parquet \
  --drug-metadata data/raw/tahoe/metadata/drug_metadata.parquet \
  --out data/processed/tahoe_selection
python -m data.stream_tahoe_panel \
  --selected-cells data/processed/tahoe_selection/selected_cells.parquet \
  --gene-metadata data/raw/tahoe/metadata/gene_metadata.parquet \
  --out data/raw/tahoe/selected_panel.h5ad
python -m data.preprocess_tahoe \
  --selected-h5ad data/raw/tahoe/selected_panel.h5ad \
  --sciplex-gene-ids data/processed/sciplex_accept/drug_disjoint_v2/gene_ids.txt \
  --out data/processed/tahoe_accept
python -m data.pathway_gsea \
  --protocol-dir data/processed/tahoe_accept \
  --prefix tahoe \
  --gmt data/raw/msigdb/h.all.v2024.1.Hs.symbols.gmt
python -m data.combine_fit_splits \
  --protocol-dir data/processed/tahoe_accept \
  --prefix tahoe \
  --out data/processed/tahoe_accept/fit
```

This downloads metadata and streams selected expression rows; it does not materialize the full
Tahoe expression corpus. On cityu, `bash scripts/prepare_tahoe_cpu.sh` runs this immutable CPU
chain. After a fresh GPU estimate is explicitly approved, build the Tahoe scGPT/MolFormer caches
with [`scripts/build_tahoe_encoder_caches.sh`](scripts/build_tahoe_encoder_caches.sh). The obsolete `external_1/external_2` Tahoe scripts
are fail-closed because they do not implement the current protocol.

## Train, package, and score

Screen only on validation using [`protocols/materialized_sweeps.json`](protocols/materialized_sweeps.json). Run long jobs through
the repository's remote experiment protocol; [`scripts/launch_train.sh`](scripts/launch_train.sh) is a foreground command
for an already detached experiment, not a background launcher.

```bash
bash scripts/launch_train.sh accept_base seed=42
python -m eval.predict_cytobridge --help
python -m eval.package_artifact --help
bash scripts/launch_eval.sh ARTIFACT_DIR GENE_PANELS_JSON SCORED_DIR
python -m eval.aggregate_benchmark --help
```

After selection, create immutable final-fit inputs with
`python -m data.combine_fit_splits`, then use `accept_final_refit` with the selected epoch count.
That mode disables validation, early stopping, and best-checkpoint selection.

The formal path does not accept hand-entered selected values. [`scripts/freeze_p1_gate.py`](scripts/freeze_p1_gate.py)
collects all 25 P1 screens, replays the lexicographic epoch rule per model family through
[`scripts/freeze_cytobridge_selection.py`](scripts/freeze_cytobridge_selection.py) and [`scripts/freeze_external_selection.py`](scripts/freeze_external_selection.py), and writes
the frozen selections to `experiments/selections/` plus the unlock gate
`experiments/gates/p1_selection_frozen.json`. The primary selection actually produced on the
AutoDL host is versioned here as [`protocols/selections/cytobridge.json`](protocols/selections/cytobridge.json)
(CytoBridge `cytobridge_09`: `loss.lam_recon=0.1`, `loss.lam_drugspec=5.0`, selected epoch 1)
together with its ranked trials table. Final sci-Plex and Tahoe refits run
through [`scripts/run_frozen_cytobridge.py`](scripts/run_frozen_cytobridge.py), which also consumes the frozen numerical-precision
and DataLoader reports ([`supplementary/gates/`](supplementary/gates/)). Tahoe therefore reuses the primary
hyperparameters and epoch without retuning.

[`scripts/campaign.py`](scripts/campaign.py) materializes the 104 registered jobs. Each command is implemented by
[`scripts/run_campaign_job.py`](scripts/run_campaign_job.py); learned jobs additionally require a confirmed fresh execution-host
preflight and exactly one exposed GPU. On RTX 5090, use [`scripts/launch_autodl_campaign_phase.sh`](scripts/launch_autodl_campaign_phase.sh)
to run a phase through [`scripts/campaign_scheduler.py`](scripts/campaign_scheduler.py) in a
detached monitored experiment. The scheduler uses all confirmed idle GPUs, never retries failed
jobs, and leaves immutable failure evidence. [`scripts/freeze_p1_gate.py`](scripts/freeze_p1_gate.py) unlocks P2/P3 only after
all 25 P1 screens complete, and [`scripts/finalize_campaign.py`](scripts/finalize_campaign.py) is the sole P4 analysis-input path.

Reference controls come from [`eval/reference_controls.py`](eval/reference_controls.py); Ridge selects alpha on validation and
refits on train+validation. Official chemCPA/biolord outputs must pass the adapter contract in
[`external/README.md`](external/README.md).

## Regenerate every table and figure

Every result in the legacy analysis is reproduced by the author-supplied supplement:

```bash
cd release_asoc
python reproduce.py
```

`reproduce.py` reads the frozen split and the stored predictions (no training, no GPU,
no network), recomputes each reported quantity with the original metric implementation,
and prints a reference-comparison verdict per row. See
[`release_asoc/`](release_asoc/) and its own LICENSE below.

## Author-supplied release supplement

The author-supplied supplement in [`release_asoc/`](release_asoc/) contains the frozen
split (65/8/9 drug lists, gene order, pair order), the stored predictions of every
audited model, and the analysis scripts, together with
[`release_asoc/reproduce.py`](release_asoc/reproduce.py): one command that recomputes
every result in the legacy analysis from these artifacts and prints a
reference-comparison verdict per row (no training, no GPU, no network). The
supplement is kept as the author's original release, which was executed on the
author's macOS machine (a few scripts under `release_asoc/code/` carry
hard-coded `/Users/cgxmac/...` paths from that environment; see
[`release_asoc/NOTES.md`](release_asoc/NOTES.md)). Its own
LICENSE (software MIT, derived data CC BY 4.0) is in
[`release_asoc/LICENSE`](release_asoc/LICENSE).

## Repository layout note

This repository is the `code/` tree of the executed acceptance workspace, which kept `protocols/`
and `experiments/` beside `code/`. The gate scripts write `experiments/selections/`,
`experiments/gates/`, and `experiments/campaign_manifest.json` at `../experiments` relative to
this checkout; rerun them inside the same workspace layout. The evidence actually produced on
the AutoDL host is versioned here under [`protocols/selections/`](protocols/selections/), [`supplementary/gates/`](supplementary/gates/), and
[`supplementary/campaign_manifest.json`](supplementary/campaign_manifest.json); [`handoff/STATUS.json`](handoff/STATUS.json) records the SHA-256 provenance
table of the executed profiles and frozen inputs.

## Legacy analysis gate

[`release/result_gate.py`](release/result_gate.py) unlocks analysis inputs only after both sci-Plex splits, Tahoe,
five-seed ablations, calibrated controls, paired comparisons, and gradient audits are complete.
The historical analysis and predictions are not valid inputs to this gate.
