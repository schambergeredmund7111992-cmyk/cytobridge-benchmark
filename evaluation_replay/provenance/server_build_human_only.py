"""Build the 2148-human-feature sci-Plex training control.

Reuses the frozen split/vehicle manifests and all cell IDs. Counts are the
original raw counts restricted to the first 2,148 (human) columns; targets,
panels, scale and pathway are rebuilt. A human-only processed h5ad is written
for a fresh scGPT cache.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

PROJ = Path("/root/autodl-tmp/0accept_revision")
sys.path.insert(0, str(PROJ / "code"))
from eval.aggregation import aggregate_logfc_by_pair  # noqa: E402
from eval.metrics import derive_context_gene_panels  # noqa: E402
from data.pathway_gsea import compute_pair_gsea, expand_pair_values_to_manifest  # noqa: E402

SRC = Path("/root/autodl-tmp/cytobridge_accept_data/processed/sciplex_accept/drug_disjoint_v2")
WORK = Path("/root/sciplex_human_only_control_20261103")
B = WORK / "benchmark"
GMT = PROJ / "code/data/raw/msigdb/h.all.v2024.1.Hs.symbols.gmt"
SCGPT_CKPT = Path("/root/autodl-tmp/cytobridge_accept_data/scgpt_ckpt")
HUMAN_IDX = WORK / "data" / "human_indices.npy"
HUMAN_GENES = WORK / "data" / "human_genes.txt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_small():
    for name in ["split_assignments.csv", "vehicle_pool_assignments.csv",
                 "vehicle_pool_manifest.json", "split_manifest.json",
                 "drug_attrition.csv", "eligible_compounds.csv",
                 "hvg_fit.json", "pathway_names.txt"]:
        p = SRC / name
        if p.exists():
            shutil.copy(p, B / name)
    for name in ["split_assignments.csv", "vehicle_pool_assignments.csv"]:
        p = SRC / name
        if p.exists():
            shutil.copy(p, B / name)
    for name in ["training_gene_panels.json", "training_gene_scale.npy"]:
        p = SRC / "splits" / name
        if p.exists():
            shutil.copy(p, B / ("original_mixed_" + name))


def main():
    B.mkdir(parents=True, exist_ok=True)
    human_idx = np.load(HUMAN_IDX).astype(np.int64)
    genes = [line.strip() for line in HUMAN_GENES.read_text().splitlines() if line.strip()]
    if len(human_idx) != 2148 or len(genes) != 2148 or not np.array_equal(human_idx, np.arange(2148)):
        raise ValueError("expected contiguous first-2148 human columns")
    if not np.array_equal(np.asarray((SRC / "gene_ids.txt").read_text().splitlines()[:2148]).astype(str),
                          np.asarray(genes)):
        raise ValueError("human gene order != original gene_ids prefix")

    splits = {
        "fit": SRC / "fit",
        "train": SRC / "splits",
        "val": SRC / "splits",
        "test": SRC / "splits",
    }
    manifest_names = {
        "fit": "sciplex_fit.parquet",
        "train": "sciplex_train.parquet",
        "val": "sciplex_val.parquet",
        "test": "sciplex_test.parquet",
    }
    count_prefix = {
        "fit": "sciplex_fit",
        "train": "sciplex_train",
        "val": "sciplex_val",
        "test": "sciplex_test",
    }
    target_data = {}
    for name, directory in splits.items():
        man = pd.read_parquet(directory / manifest_names[name]).reset_index(drop=True)
        pre = count_prefix[name]
        treated = np.asarray(np.load(directory / f"{pre}_treated_counts.npy", mmap_mode="r")[:, :2148],
                             dtype=np.float32)
        input_c = np.asarray(np.load(directory / f"{pre}_input_control_counts.npy", mmap_mode="r")[:, :2148],
                             dtype=np.float32)
        truth_c = np.asarray(np.load(directory / f"{pre}_truth_control_counts.npy", mmap_mode="r")[:, :2148],
                             dtype=np.float32)
        np.save(B / f"{name}_treated_counts.npy", treated)
        np.save(B / f"{name}_input_control_counts.npy", input_c)
        np.save(B / f"{name}_truth_control_counts.npy", truth_c)
        man.to_parquet(B / f"{name}.parquet", index=False)
        _, logfc, meta = aggregate_logfc_by_pair(treated, treated, truth_c,
                                                 man.drug_id, man.context_id)
        meta["split"] = "validation" if name == "val" else name
        meta["dataset"] = "sciplex"
        np.savez_compressed(B / f"{name}_targets.npz", true=logfc.astype(np.float32),
                            gene_ids=np.asarray(genes))
        meta.to_csv(B / f"{name}_targets_metadata.csv", index=False)
        old_meta_path = directory / f"{name.replace('fit', 'train')}_targets_metadata.csv"
        if old_meta_path.exists():
            old = pd.read_csv(old_meta_path)
            if "pair_id" in old.columns and list(meta.pair_id) != list(old.pair_id):
                raise ValueError(f"{name} pair order changed")
        target_data[name] = (logfc.astype(np.float32), meta)
        print(name, "cells", len(man), "pairs", len(meta), "genes", treated.shape[1], flush=True)

    fit_true, fit_meta = target_data["fit"]
    panels = derive_context_gene_panels(fit_true, fit_meta["context_id"], top_k=500)
    (B / "training_gene_panels.json").write_text(
        json.dumps({str(k): [int(x) for x in v] for k, v in sorted(panels.items())}, indent=2) + "\n")
    old_panels_path = SRC / "splits" / "training_gene_panels.json"
    old_panels = {k: [int(i) for i in v if int(i) < 2148]
                  for k, v in json.loads(old_panels_path.read_text()).items()}
    (B / "training_gene_panels_old_human.json").write_text(
        json.dumps({k: v for k, v in sorted(old_panels.items())}, indent=2) + "\n")
    scale = np.maximum(np.std(fit_true, axis=0, ddof=0), 1e-3).astype(np.float32)
    np.save(B / "training_gene_scale.npy", scale)
    copy_small()

    print("pathway GSEA human-only ...", flush=True)
    t0 = time.time()
    pair_gsea, pathway_names = compute_pair_gsea(fit_true, np.asarray(genes), GMT, n_permutations=1000)
    expanded = expand_pair_values_to_manifest(pair_gsea, fit_meta, pd.read_parquet(B / "fit.parquet"))
    np.save(B / "fit_pathway_gsea.npy", np.asarray(expanded, dtype=np.float32))
    (B / "pathway_names.json").write_text(json.dumps(pathway_names, indent=2) + "\n")
    print("pathway done", pair_gsea.shape, f"{time.time()-t0:.1f}s", flush=True)

    # Human-only processed h5ad for scGPT (raw counts; X re-normalized on 2148).
    print("writing human-only processed h5ad ...", flush=True)
    adata = ad.read_h5ad(SRC / "sciplex_processed.h5ad")
    human = adata[:, :2148].copy()
    counts = human.layers["counts"].copy()
    out = ad.AnnData(X=counts.copy(), obs=human.obs.copy(),
                     var=pd.DataFrame(index=pd.Index(genes, name="gene_symbol")))
    out.layers["counts"] = counts
    sc.pp.normalize_total(out, target_sum=1.0e4)
    sc.pp.log1p(out)
    out.write_h5ad(WORK / "data" / "sciplex_human_processed.h5ad")
    print("wrote human h5ad", out.shape, flush=True)

    # Fresh scGPT cache from human-only normalized X.
    cache_dir = WORK / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / "scgpt_emb.npy"
    if cache.exists():
        raise FileExistsError(cache)
    print("building scGPT cache ...", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJ / "code")
    env["CUDA_VISIBLE_DEVICES"] = "0"
    subprocess.run([
        sys.executable, str(PROJ / "code/cytobridge/encoders/scgpt_wrapper.py"),
        "--adata", str(WORK / "data" / "sciplex_human_processed.h5ad"),
        "--out", str(cache),
        "--ckpt", str(SCGPT_CKPT),
        "--batch-size", "32", "--device", "cuda", "--precision", "fp32",
        "--seed", "20260710",
    ], check=True, env=env)
    provenance = json.loads(Path(str(cache) + ".provenance.json").read_text())
    print("scGPT cache done", provenance.get("output_shape"), provenance.get("output_sha256"), flush=True)

    protocol = {
        "protocol_name": "sciplex_human_only_control_20261103",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "design": "filtered-original-HVG human-only training control",
        "source": str(SRC),
        "gene_space": "2148 human features from the frozen mixed 3000 list; mouse 852 excluded",
        "n_genes": 2148,
        "unchanged": {
            "split_assignments": str(SRC / "split_assignments.csv"),
            "vehicle_pool_assignments": str(SRC / "vehicle_pool_assignments.csv"),
            "seeds": [11, 23, 42, 67, 101],
            "model_config": "cytobridge_09; epoch 1; lam_drugspec=5.0; lam_recon=0.1; bf16-mixed",
            "fit_definition": "train+val refit; test held out",
        },
        "changed": {
            "gene_space": "2148 human features",
            "normalization": "human-only X for scGPT cache; training counts restricted to 2148 human columns",
            "targets_scaler_panels_pathway": "rebuilt from human-only counts",
            "n_genes": 2148,
        },
        "old_mixed_results": "retained as the original mixed-space protocol; not merged with human-only rows",
        "hashes": {
            "human_genes": sha256(HUMAN_GENES),
            "fit_targets": sha256(B / "fit_targets.npz"),
            "test_targets": sha256(B / "test_targets.npz"),
            "fit_pathway_gsea": sha256(B / "fit_pathway_gsea.npy"),
            "training_gene_panels": sha256(B / "training_gene_panels.json"),
            "scgpt_cache": sha256(cache),
            "scgpt_provenance": sha256(Path(str(cache) + ".provenance.json")),
        },
    }
    (B / "protocol_frozen.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    cache_prov = {
        "scgpt": provenance,
        "scgpt_rebuilt_reason": "original cache used the mixed 3000 h5ad with a mixed library-size denominator; human-only X is required",
        "molformer": json.loads((SRC.parents[3] / "cache/sciplex_accept/drug_disjoint_v2/molformer_emb.npz.provenance.json").read_text())
        if (SRC.parents[3] / "cache/sciplex_accept/drug_disjoint_v2/molformer_emb.npz.provenance.json").exists() else {},
        "molformer_reused": True,
    }
    (B / "cache_provenance.json").write_text(json.dumps(cache_prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checks = {
        "human_gene_count": 2148,
        "fit_cells": len(pd.read_parquet(B / "fit.parquet")),
        "fit_pairs": len(fit_meta),
        "test_cells": len(pd.read_parquet(B / "test.parquet")),
        "test_targets": list(np.load(B / "test_targets.npz")["true"].shape),
        "panels_size": {k: len(v) for k, v in panels.items()},
        "old_human_panel_sizes": {k: len(v) for k, v in old_panels.items()},
        "pathway_shape": list(np.asarray(expanded).shape),
        "scgpt_cache_shape": provenance.get("output_shape"),
        "scgpt_cache_sha256": sha256(cache),
        "split_vehicle_files": [p.name for p in [SRC / "split_assignments.csv", SRC / "vehicle_pool_assignments.csv"]],
    }
    (B / "build_checks.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    (WORK / "STATUS.md").write_text(
        "# STATUS — sciplex human-only control\n\n"
        f"- build completed UTC: {datetime.now(timezone.utc).isoformat()}\n"
        "- 2148 human features; 852 mouse excluded\n"
        f"- fit cells/pairs: {checks['fit_cells']}/{checks['fit_pairs']}\n"
        f"- test cells: {checks['test_cells']}\n"
        f"- scGPT cache: {checks['scgpt_cache_shape']} sha256 {checks['scgpt_cache_sha256']}\n"
        "- next: full seed11 training, then serial matrix.\n",
        encoding="utf-8",
    )
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    import os
    main()
