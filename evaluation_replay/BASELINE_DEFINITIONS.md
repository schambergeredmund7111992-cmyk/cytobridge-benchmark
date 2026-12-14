# Baseline definitions — context-mean and ridge (2026-11-03)

## 1. Summary

The old mixed-space **0.5153** and the new human-only **0.5000** are not conflicting values of the same baseline; they are two different definitions:

- **Old 0.5153 = context-mean cell-embedding control (mixed space, 3,000 features).** It uses `scgpt_emb_contextmean.npy` as the cell input and the `batchblind-seed11` checkpoint, with `plate_specific_inference.py` generating predictions per item. Each context has 48 distinct prediction rows (varying with the plate/input reference), so it is **plate/input-reference-dependent** and a partial batch control; the decoder still receives each item's input-control profile. 0.5153 is the Stage A rescoring of this artifact on M/Hpanel.

- **New 0.5000 = context-mean logFC baseline (human-only, 2,148 features).** It uses the mean of fit targets (train+val) per context as the same prediction vector for all items in that context; each context has only one unique prediction row, with no drug or plate information. 0.5000 is the single-fit baseline under the new human-only protocol.

Therefore the main text and tables must name them separately; 0.5153 and 0.5000 must not be treated as two versions of the same Mean baseline. The old mixed-space 0.5153 may appear only in historical/sensitivity tables, labeled as the context-mean cell-embedding control.

## 2. Evidence chain for the old 0.5153

- Generation command: step 3 of `manifests/SERVER_PHASE_V3.md`:
  - checkpoint: `revision_work/reruns/batchblind-seed11/training/ckpts/last.ckpt`
  - cell embedding: `scgpt_emb_contextmean.npy`
  - inference: `plate_specific_inference.py`
  - output: `plate_v3/contextmean_seed11.npz`
- Local artifact: `revision_delivery/sciplex_human_only_control_20261103/data/contextmean_seed11.npz`
  - keys: `pred`, `truth`, `input_reference`, `truth_reference`, `gene_ids`
  - shapes: pred (144, 3000), truth (144, 3000)
  - 48 items per context; pred has 48 unique rows (for A549, K562 and MCF7 alike) -> predictions vary with the item's input reference and are not constant within a context.
- Stage A scoring: `sciplex_human_only_control_20261103/outputs/stageA/rescoring_summary.csv`
  - contextmean, M: 0.5152777777777778 [0.4441536458333333, 0.5859953703703703]
  - contextmean, Hpanel: 0.5152777777777778 [0.4441536458333333, 0.5859953703703703]
  - contextmean, Hall: 0.5184027777777778 [0.43888165509259264, 0.5948538773148149]
- Old mixed Hpanel versus new human old-human panel: `sciplex_human_only_control_20261103/old_vs_human_common_panel.csv`
  - old_mixed_Hpanel_mean = 0.5152777777777778
  - new_human_old_panel_mean = 0.5
  - delta = -0.015277777777777835

**Limitation/gap:** the local package retains the checkpoint path, cache name, inference command, artifact and scores. The complete source of `plate_specific_inference.py` was not retained in the local delivery package, so the formula "context-mean cell embedding + per-item input reference" is established jointly by the command, cache name, CODE_AUDIT (`context-mean cell-embedding control (partial; not fully batch-blind)`) and the prediction-row structure, rather than confirmed by a line-by-line rerun of the source. No contrary evidence was found.

## 3. Definition of the new 0.5000

- Generation script: `sciplex_human_only_control_20261103/scripts/reference_controls_human.py`
  - the `true` values in `fit_targets.npz` are averaged by `context_id`;
  - each item uses the same mean vector for its context;
  - audit: `method = context mean of fit targets (train+val)`, `same prediction within a context; no drug information`.
- Artifact: `sciplex_human_trained_random_closeout_20261103/predictions_trained/contextmean.npz`
  - 48 items per context; pred has only one unique row (A549, K562 and MCF7 each have 1), in direct contrast to the 48 unique rows of the old artifact.
- Score: 0.5000 [0.40653935185185186, 0.5961270254629629], single fit, no seed SD.
- Symmetry of the complete candidate pool makes the point estimate 0.5; the wide drug-bootstrap CI comes from per-drug rank heterogeneity within the fixed candidate pool, not from a float32 artifact. Float32 tie-breaking is a separate small numerical issue (see `tahoe_mapping_fixed_v4_20261103/contextmean_statistical_note.md`).

## 4. The two ridge fits

| Name | Training space | Input | Regularization/selection | Output | Plate dependence | Artifact | Result |
|---|---|---|---|---|---|---|---|
| mixed-space ridge | 3,000 mixed | Morgan radius 2 / 2,048 bits + context indicators | alpha 1.0, frozen selection | native pair-level logFC, no second vehicle subtraction | no (no plate input; reused by drug/context) | `biolord_ridge_v3_20261102/predictions/ridge_v3.npz` | 0.4969 [0.4103, 0.5896] |
| human-only ridge | 2,148 human | Morgan radius 2 / 2,048 bits + context indicators | alpha 0.01, validation-selected, refit on train+val | native 2,148 logFC, no second vehicle subtraction | no (no plate input) | `sciplex_human_only_control_20261103/predictions/ridge.npz` | 0.4920 [0.4052, 0.5823] |

The two rows must not be mixed under the same name; `BASELINE_DEFINITIONS.csv` provides machine-readable fields.

## 5. Machine-readable file

See `baseline_definitions.csv`. Fields: `model_label, protocol, training_space, input, output_space, fit_data, reference, plate_dependent, panel_candidates, n_items, n_drugs, artifact_path, reported_mean, reported_ci, notes`.
