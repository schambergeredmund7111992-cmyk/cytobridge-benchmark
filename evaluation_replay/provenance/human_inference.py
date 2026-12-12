"""Plate-specific inference for the 2148-gene human-only sci-Plex control."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def sha256_strings(values) -> str:
    h = hashlib.sha256()
    for value in values:
        b = str(value).encode("utf-8")
        h.update(len(b).to_bytes(8, "little")); h.update(b)
    return h.hexdigest()


def plate_groups(manifest, treated, input_ctrl, truth_ctrl, *, min_cells, split):
    manifest = manifest.copy()
    manifest["drug_s"] = manifest.drug_id.astype(str).str.strip()
    records, vectors = [], []
    for (drug, context, batch), idx in manifest.groupby(
            ["drug_s", "cell_line", "batch"], sort=True).indices.items():
        idx = np.sort(np.asarray(list(idx), dtype=int))
        if len(idx) < min_cells:
            continue
        records.append(dict(
            drug_id=str(drug), context_id=str(context), batch=str(batch), split=split,
            n_cells=len(idx),
            input_control_ids_sha256=sha256_strings(manifest.iloc[idx]["input_control_cell_id"].astype(str)),
            treatment_ids_sha256=sha256_strings(manifest.iloc[idx]["treated_cell_id"].astype(str))))
        vectors.append(dict(
            treated=np.asarray(treated[idx], dtype=np.float64).mean(0),
            input_control=np.asarray(input_ctrl[idx], dtype=np.float64).mean(0),
            truth_control=np.asarray(truth_ctrl[idx], dtype=np.float64).mean(0),
            control_cell_idx=manifest.iloc[idx]["control_cell_idx"].to_numpy(dtype=int)))
    return pd.DataFrame(records), vectors


def load_drug_cache(path):
    z = np.load(path, allow_pickle=True)
    return z["tokens"], z["masks"], [str(x) for x in z["drug_ids"]]


def split_arrays(bench: Path, split: str):
    return (pd.read_parquet(bench / f"{split}.parquet"),
            np.load(bench / f"{split}_treated_counts.npy", mmap_mode="r"),
            np.load(bench / f"{split}_input_control_counts.npy", mmap_mode="r"),
            np.load(bench / f"{split}_truth_control_counts.npy", mmap_mode="r"))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--cell-emb", type=Path, required=True)
    ap.add_argument("--drug-emb", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-cells", type=int, default=10)
    ap.add_argument("--num-threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.num_threads)
    from eval.run_internal import load_model
    model = load_model(args.ckpt, device="cpu")
    cell_emb = np.load(args.cell_emb, mmap_mode="r")
    tokens, masks, drug_ids = load_drug_cache(args.drug_emb)
    lookup = {str(d).strip(): i for i, d in enumerate(drug_ids)}
    gene_ids = np.asarray(np.load(args.benchmark / "test_targets.npz")["gene_ids"]).astype(str)

    fit_records, fit_truths, fit_input, fit_truth_ref = [], [], [], []
    for split in ("train", "val"):
        meta, treated, input_c, truth_c = split_arrays(args.benchmark, split)
        rec, vec = plate_groups(meta, treated, input_c, truth_c, min_cells=args.min_cells, split=split)
        fit_records.append(rec)
        fit_truths.extend([np.log1p(v["treated"]) - np.log1p(v["truth_control"]) for v in vec])
        fit_input.extend([v["input_control"] for v in vec])
        fit_truth_ref.extend([v["truth_control"] for v in vec])
    fit_meta = pd.concat(fit_records, ignore_index=True)
    fit_truth = np.stack(fit_truths).astype(np.float32) if fit_truths else np.zeros((0, len(gene_ids)), np.float32)
    np.savez_compressed(args.out.with_name(args.out.stem + "_fit_plate_truths.npz"),
                        truth=fit_truth,
                        input_reference=np.stack(fit_input).astype(np.float32) if fit_input else np.zeros((0, len(gene_ids)), np.float32),
                        truth_reference=np.stack(fit_truth_ref).astype(np.float32) if fit_truth_ref else np.zeros((0, len(gene_ids)), np.float32),
                        gene_ids=gene_ids)
    fit_meta.to_csv(args.out.with_name(args.out.stem + "_fit_plate_truths.csv"), index=False)

    test_meta, treated, input_c, truth_c = split_arrays(args.benchmark, "test")
    rec, vec = plate_groups(test_meta, treated, input_c, truth_c, min_cells=args.min_cells, split="test")
    preds, truths, in_refs, tr_refs = [], [], [], []
    for j in range(len(rec)):
        row = rec.iloc[j]; v = vec[j]; drug = str(row.drug_id)
        if drug not in lookup:
            raise KeyError(drug)
        idx = lookup[drug]
        cell = np.asarray(cell_emb[np.asarray(v["control_cell_idx"], dtype=int)], dtype=np.float32).mean(0)
        if cell.ndim == 1: cell = cell[None, :]
        cell_t = torch.from_numpy(cell[None, :, :]).float()
        drug_t = torch.from_numpy(tokens[idx][None, :, :]).float()
        mask_t = torch.from_numpy(masks[idx][None, :]).bool()
        input_mean = np.asarray(v["input_control"], dtype=np.float64)
        out = model(cell_t, drug_t, mask_t,
                    control_counts=torch.from_numpy(input_mean[None, :]).float())
        pred_mu = out["mu"][0].detach().cpu().numpy().astype(np.float64)
        preds.append((np.log1p(pred_mu) - np.log1p(input_mean)).astype(np.float32))
        truths.append((np.log1p(np.asarray(v["treated"], dtype=np.float64)) -
                       np.log1p(np.asarray(v["truth_control"], dtype=np.float64))).astype(np.float32))
        in_refs.append(input_mean.astype(np.float32))
        tr_refs.append(np.asarray(v["truth_control"], dtype=np.float32))
        if (j + 1) % 25 == 0:
            print("plate inference", j + 1, "/", len(rec), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, pred=np.stack(preds), truth=np.stack(truths),
                        input_reference=np.stack(in_refs), truth_reference=np.stack(tr_refs),
                        gene_ids=gene_ids)
    rec.to_csv(args.out.with_name(args.out.stem + "_metadata.csv"), index=False)
    print("wrote", args.out, "items", len(rec), "genes", len(gene_ids))


if __name__ == "__main__":
    main()
