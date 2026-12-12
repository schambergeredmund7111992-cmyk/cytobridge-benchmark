"""Map biolord per-cell test predictions onto the frozen v3 plate-specific arrays.

Reuse only: no training, no checkpoint reload. The biolord exporter stored
pred_log1p in the official external-data space (export metadata:
expression_space = log1p_raw_counts). For each (drug, context, batch) group we
form the predicted pseudobulk in the same way the official runtime scores it
(predicted_counts = expm1(max(pred_log1p, 0))), average over the group's
predicted treated cells, and convert with the v3 input vehicle:

    pred_logFC = log1p(mean_cells expm1(pred_log1p)) - log1p(input_reference)

truth / input_reference / truth_reference / gene_ids are copied from the frozen
v3 arrays so every model is scored on identical truth and vehicle pools.

Strong checks: row order equals the frozen test parquet treated-cell order;
per-group cell counts and the v3 input/treatment cell-id SHA256 values match.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--biolord-pred", type=Path, required=True)
    ap.add_argument("--v3-ref", type=Path, required=True)
    ap.add_argument("--v3-meta", type=Path, required=True)
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()

    ref = np.load(args.v3_ref, allow_pickle=True)
    truth = ref["truth"]
    input_reference = ref["input_reference"]
    truth_reference = ref["truth_reference"]
    gene_ids = np.asarray(ref["gene_ids"]).astype(str)
    meta = pd.read_csv(args.v3_meta)

    z = np.load(args.biolord_pred, allow_pickle=True)
    pred_log1p = np.asarray(z["pred_log1p"], dtype=np.float64)
    row_ids = [str(r).split("::")[-1] for r in z["row_ids"]]
    b_gene = np.asarray(z["gene_ids"]).astype(str)
    if not np.array_equal(b_gene, gene_ids):
        raise ValueError("biolord gene order differs from frozen v3 arrays")

    test = pd.read_parquet(args.split_dir / "sciplex_test.parquet")
    treated_ids = list(test.treated_cell_id.astype(str))
    if row_ids != treated_ids:
        raise ValueError("biolord prediction rows differ from frozen test parquet order")
    if pred_log1p.shape != (len(test), len(gene_ids)):
        raise ValueError(f"unexpected prediction shape {pred_log1p.shape}")

    test = test.copy()
    test["drug_s"] = test.drug_id.astype(str).str.strip()
    groups = test.groupby(["drug_s", "cell_line", "batch"], sort=True).indices
    if len(groups) != len(meta):
        raise ValueError(f"group count {len(groups)} != v3 metadata rows {len(meta)}")

    preds = []
    audits = []
    for i, r in meta.iterrows():
        key = (str(r.drug_id).strip(), str(r.context_id), str(r.batch))
        if key not in groups:
            raise KeyError(f"missing test group {key}")
        idx = np.sort(np.asarray(list(groups[key]), dtype=int))
        treat_ids = test.iloc[idx].treated_cell_id.astype(str)
        input_ids = test.iloc[idx].input_control_cell_id.astype(str)
        if len(idx) != int(r.n_cells):
            raise ValueError(f"n_cells mismatch {key}: {len(idx)} vs {r.n_cells}")
        if sha256_strings(treat_ids) != str(r.treatment_ids_sha256):
            raise ValueError(f"treated cell-id hash mismatch {key}")
        if sha256_strings(input_ids) != str(r.input_control_ids_sha256):
            raise ValueError(f"input control cell-id hash mismatch {key}")
        counts = np.expm1(np.maximum(pred_log1p[idx], 0.0)).mean(axis=0)
        pred_logfc = np.log1p(counts) - np.log1p(np.asarray(input_reference[i], dtype=np.float64))
        preds.append(pred_logfc.astype(np.float32))
        audits.append(dict(key="||".join(key), n_cells=int(len(idx)),
                           n_negative_entries=int((pred_log1p[idx] < 0).sum())))

    pred = np.stack(preds)
    if not np.isfinite(pred).all():
        raise FloatingPointError("non-finite v3 predictions")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, pred=pred, truth=truth,
                        input_reference=input_reference,
                        truth_reference=truth_reference,
                        gene_ids=gene_ids)
    args.out.with_name(args.out.stem + "_metadata.csv").write_text(
        args.v3_meta.read_text(encoding="utf-8"), encoding="utf-8")
    payload = dict(seed=args.seed, items=int(len(meta)), genes=int(len(gene_ids)),
                   biolord_pred=str(args.biolord_pred), v3_ref=str(args.v3_ref),
                   conversion="pred_logFC = log1p(mean_cells expm1(max(pred_log1p,0))) - log1p(input_reference)",
                   truth_source="frozen v3 truth (identical across models)",
                   checks=dict(rows=len(test), row_order="frozen test parquet treated-cell order",
                               gene_order="identical to v3", n_cells_and_sha="all match"),
                   neg_entries_total=int(sum(a["n_negative_entries"] for a in audits)))
    args.out.with_name(args.out.stem + "_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("wrote", args.out, "items", len(meta), "genes", len(gene_ids))


if __name__ == "__main__":
    main()
