"""Convert chemCPA final_refit per-cell predictions to v3 plate-specific arrays.

chemCPA outputs predicted log1p expression for every treated test cell, generated
from that cell's input-reference control (never truth control). The benchmark
protocol maps external outputs back with expm1, pseudobulks by (drug, context,
plate), and takes logFC against the input-reference pseudobulk. Truth uses the
independent truth vehicle. Gene order is verified against the frozen test
targets before any array is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_strings(values) -> str:
    h = hashlib.sha256()
    for value in values:
        b = str(value).encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-npz", type=Path, required=True)
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--min-cells", type=int, default=10)
    args = ap.parse_args()

    z = np.load(args.pred_npz, allow_pickle=True)
    pred_log1p = np.asarray(z["pred_log1p"], dtype=np.float64)
    pred_gene = np.asarray(z["gene_ids"]).astype(str)
    row_ids = np.asarray(z["row_ids"]).astype(str)

    with np.load(args.split_dir / "test_targets.npz") as tz:
        gene_ids = np.asarray(tz["gene_ids"]).astype(str)
    if not np.array_equal(pred_gene, gene_ids):
        raise ValueError("chemCPA prediction gene order differs from frozen test targets")

    meta = pd.read_parquet(args.split_dir / "sciplex_test.parquet")
    treated = np.load(args.split_dir / "sciplex_test_treated_counts.npy", mmap_mode="r")
    input_ctrl = np.load(args.split_dir / "sciplex_test_input_control_counts.npy", mmap_mode="r")
    truth_ctrl = np.load(args.split_dir / "sciplex_test_truth_control_counts.npy", mmap_mode="r")

    import anndata as ad

    export = ad.read_h5ad(args.export, backed="r")
    obs = export.obs
    exp_rows = obs[(obs["benchmark_split"].astype(str) == "test") & (obs["control"].astype(int) == 0)]
    if len(exp_rows) != len(meta):
        raise ValueError(f"export test treated rows {len(exp_rows)} != manifest {len(meta)}")
    if not np.array_equal(
        exp_rows["source_cell_id"].astype(str).to_numpy(),
        meta["treated_cell_id"].astype(str).to_numpy(),
    ):
        raise ValueError("export test treated order differs from frozen manifest")
    if not np.array_equal(row_ids, exp_rows.index.astype(str).to_numpy()):
        raise ValueError("prediction npz row_ids differ from export test rows")
    if pred_log1p.shape != (len(meta), len(gene_ids)):
        raise ValueError(f"prediction shape {pred_log1p.shape} != {(len(meta), len(gene_ids))}")

    meta = meta.copy()
    meta["drug_s"] = meta.drug_id.astype(str).str.strip()
    records, preds, truths, input_refs, truth_refs = [], [], [], [], []
    for (drug, context, batch), idx in meta.groupby(
        ["drug_s", "cell_line", "batch"], sort=True
    ).indices.items():
        idx = np.sort(np.asarray(list(idx), dtype=int))
        if len(idx) < args.min_cells:
            continue
        pred_counts = np.expm1(np.maximum(pred_log1p[idx], 0.0))
        pred_mean = pred_counts.mean(0)
        input_mean = np.asarray(input_ctrl[idx], dtype=np.float64).mean(0)
        treated_mean = np.asarray(treated[idx], dtype=np.float64).mean(0)
        truth_mean = np.asarray(truth_ctrl[idx], dtype=np.float64).mean(0)
        preds.append((np.log1p(pred_mean) - np.log1p(input_mean)).astype(np.float32))
        truths.append((np.log1p(treated_mean) - np.log1p(truth_mean)).astype(np.float32))
        input_refs.append(input_mean.astype(np.float32))
        truth_refs.append(truth_mean.astype(np.float32))
        records.append(
            dict(
                drug_id=str(drug),
                context_id=str(context),
                batch=str(batch),
                split="test",
                n_cells=len(idx),
                input_control_ids_sha256=sha256_strings(
                    meta.iloc[idx]["input_control_cell_id"].astype(str)
                ),
                treatment_ids_sha256=sha256_strings(
                    meta.iloc[idx]["treated_cell_id"].astype(str)
                ),
            )
        )
    pred = np.stack(preds)
    truth = np.stack(truths)
    if pred.shape[1] != len(gene_ids) or not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("invalid converted arrays")
    out = args.out_prefix
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out) + ".npz",
        pred=pred,
        truth=truth,
        input_reference=np.stack(input_refs),
        truth_reference=np.stack(truth_refs),
        gene_ids=gene_ids,
    )
    pd.DataFrame(records).to_csv(str(out) + "_metadata.csv", index=False)
    diag = {
        "items": int(pred.shape[0]),
        "genes": int(pred.shape[1]),
        "clipped_fraction": float((pred_log1p < 0).mean()),
        "negative_log1p_fraction_before_clip": float((pred_log1p < 0).mean()),
        "pred_mean_range": [float(pred.min()), float(pred.max())],
        "truth_mean_range": [float(truth.min()), float(truth.max())],
        "input_equal_truth_reference": bool(
            np.allclose(np.stack(input_refs), np.stack(truth_refs))
        ),
        "uses_truth_control_in_prediction": False,
    }
    (Path(str(out) + "_diagnostics.json")).write_text(
        json.dumps(diag, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(diag, sort_keys=True))


if __name__ == "__main__":
    main()
