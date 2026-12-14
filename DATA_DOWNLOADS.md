# Data and Checkpoint Sources

Historical archive DOI: [10.5281/zenodo.21912287](https://doi.org/10.5281/zenodo.21912287)

This repository contains only source code (~30K lines). Large binary files — datasets,
pretrained checkpoints, cached embeddings, trained model weights, and experiment results —
are distributed via Google Drive and Zenodo.

## Current evaluation replay

The complete matching data/code archive is published as **Zenodo v8** at [10.5281/zenodo.25199279](https://doi.org/10.5281/zenodo.25199279). The GitHub replay files match its submitted S1 archive; the four archive checksums are recorded in `evaluation_replay/validation/submission_archive_manifest.json`.

The current code, benchmark targets, frozen results and plotting sources are in [evaluation_replay/](evaluation_replay/). The complete **S1-S4 Data** archives for the 14 December 2026 PLOS resubmission are provided in [evaluation-replay-20261214](https://github.com/schambergeredmund7111992-cmyk/cytobridge-benchmark/releases/tag/evaluation-replay-20261214). Extract all four archives into one directory and run `python run_all.py --out replayed`. This covers the human-only six-model sci-Plex evaluation and the bounded four-model Tahoe check; it requires no GPU or retraining.

This release fixes the cross-plate negative control: cross-plate queries remain fixed while candidate truth labels are permuted within target plate/context. The observed repeat score remains 0.7365162037; the corrected null mean is 0.5000056424 (2,000 permutations, seed 20260710). It also includes the regression test and updated publication plotting sources. Earlier releases retain the previous control and should not be substituted for this version.

The older workflows and release_asoc/ below retain historical protocols and results. They do not replace this version.

## Google Drive (recommended for large datasets)

All binary artifacts live in one shared folder:

[Google Drive shared folder](https://drive.google.com/drive/folders/1oSdZp8M1Sp39Vph9JLqrXt3PrVQJP8VF)

| File (inside the shared folder) | Contents | Size |
|---|---|---|
| `result.tar.gz` | P1/P2/P3 experiment results (104 jobs, all predictions and metrics) | 432 MB |
| `SrivatsanTrapnell2020_sciplex3.h5ad` | Raw sci-Plex 3 dataset (~500K cells, 3 cell lines, 188 drugs) | 2.4 GB |
| `tahoe_data_merged.tar.gz` | Tahoe-100M selected panel (metadata + expression) | 703 MB |
| `tahoe_from_local.h5ad` | Tahoe preprocessed AnnData (gene-aligned with sci-Plex) | 603 MB |
| `tahoe_expression_data.tar.gz` | Tahoe raw expression matrix | 173 MB |
| `checkpoints.zip` | Trained model checkpoints | 2.43 GB |

## Historical Zenodo snapshot

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21912287.svg)](https://doi.org/10.5281/zenodo.21912287)

Source code snapshot and small figure-reproduction data are archived at
[10.5281/zenodo.21912287](https://doi.org/10.5281/zenodo.21912287) (version v1.0.3;
all-version DOI: [10.5281/zenodo.21911960](https://doi.org/10.5281/zenodo.21911960)).

## Direct download of public datasets

If you prefer to download raw data directly from public sources:

| Dataset | Source | Command |
|---|---|---|
| **sci-Plex** | GEO GSE139944 / scPerturb | `python -m data.download --target sciplex --out data/raw/` |
| **MSigDB Hallmark** | GSEA/MSigDB v2024.1 | Download `h.all.v2024.1.Hs.symbols.gmt` to `data/raw/msigdb/` |
| **Tahoe-100M** | HuggingFace `tahoebio/Tahoe-100M` | `python -m data.download_tahoe_metadata --out data/raw/tahoe` |

## Setup after download

### sci-Plex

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

If you use `SrivatsanTrapnell2020_sciplex3.h5ad` from the Google Drive folder instead,
place it at `data/raw/sciplex/SrivatsanTrapnell2020_sciplex3.h5ad` (the default `--input`);
`--fetch_pubchem` then only refreshes the SMILES table when needed.

### Tahoe

Tahoe preprocessing depends on the sci-Plex protocol output above (`gene_ids.txt`).

```bash
tar -xzf tahoe_expression_data.tar.gz -C data/raw/tahoe/
tar -xzf tahoe_data_merged.tar.gz -C data/processed/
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

### Results (regenerate legacy plots)

The legacy plots are in [`release_asoc/figures/`](release_asoc/figures/); every
reported number is reproduced by one command (no downloads beyond this
repository):

```bash
cd release_asoc
python reproduce.py
```

`reproduce.py` reads the frozen split and the stored predictions and prints a
reference-comparison verdict per row; the per-cell treated/control counts and
the gene order it needs are shipped inside `release_asoc/`.

## Compute environment

All experiments used a single NVIDIA RTX 5090 32GB via AutoDL. Total GPU usage: ~98 hours.

## Issues

If you encounter download issues, please open a GitHub issue or contact:
[cgx510510@gmail.com](mailto:cgx510510@gmail.com) (G. Chen).
