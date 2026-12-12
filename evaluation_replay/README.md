# Frozen-prediction evaluation replay

This version contains the completed human-only sci-Plex and Tahoe evaluation code, frozen results, benchmark targets, provenance and plotting assets. It replays stored predictions; it does not retrain models.

## Quick start

From this directory, download the three prediction assets from [evaluation-replay-20261212](https://github.com/schambergeredmund7111992-cmyk/cytobridge-benchmark/releases/tag/evaluation-replay-20261212), then extract each into this directory:

```bash
python -m zipfile -e sciplex_full_random_predictions.zip .
python -m zipfile -e sciplex_baseline_predictions.zip .
python -m zipfile -e tahoe_predictions.zip .
python -m pip install -r requirements.txt
python run_all.py --out replayed
```

The entry point verifies CHECKSUMS.sha256, runs seven scorer property checks and two independent-reference rejection checks, and recomputes 10,000 shared-permutation scores, paired intervals, matched correlations and the 2,000-draw cross-plate calibration. It compares numeric outputs with frozen CSVs at tolerance 1e-12 and writes replayed/verification.json. No GPU, server connection or model checkpoint is required.

## Evaluation scope

- sci-Plex: 2,148 human features, 24 test drugs, 144 plate items, three contexts; six models/fits. Four neural arms have seeds 11, 23, 42, 67, 101; ridge and context mean are single fits.
- Tahoe: 2,101 human features, 14 test drugs, 140 items, ten contexts and one plate. Full and random-token have five seeds; ridge and context mean are single fits.
- Separate input-reference and truth-reference vehicles; independent plate-item truth checks; candidate drugs restricted to the same plate/context.
- Conditional intervals resample fixed query-drug scores. They do not represent training or drug-split variation. All five primary full-versus-comparator intervals include zero; no advantage or equivalence is established.
- Human panels use fit=train+validation targets and the human subset of the original HVG selection. This is not fresh human-only HVG selection. Inherited configurations and descriptor differences are documented in protocol_final.md and model_table.csv.
- Cross-plate repeats use one experiment and are neither independent biological replication nor a prediction upper bound. The historical minimum-vehicle threshold remains unrecovered; actual pool counts are supplied.

## Files

- code/: scoring, calibration, correlations and plotting.
- outputs/: frozen numeric references; final_* are the authoritative current results. Earlier main_* files and historical/ are retained sensitivity records.
- benchmark/: targets, gene order, panels, cohort/split/exclusion records and vehicle manifests.
- provenance/ and training_adapters/: input checks, training records, descriptor definitions and inspection sources. These are not a complete training environment or checkpoint release.
- figure_assets/: retained vector diagrams, exact similarity example and configuration verification.
- predictions/: populated by extracting the three download assets.
- CHECKSUMS.sha256: combined manifest for the versioned core and downloaded predictions.

## Plots

Use Python 3.11+ for plot export.

```bash
python -m pip install -r requirements-figures.txt
python code/render_main_figures.py --out rendered_figures
```

This generates six plots as PDF, SVG and 600-dpi TIFF. The similarity example is the first sorted plate/context block. All numeric panels use the frozen current outputs.

Source data: sci-Plex GEO GSE139944 and Tahoe-100M (tahoebio/Tahoe-100M). Upstream sources retain their own licenses; repository licensing applies to the added code. Large checkpoints, embedding caches and raw expression downloads are not included.
