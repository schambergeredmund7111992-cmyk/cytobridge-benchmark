#!/usr/bin/env python
"""E1: plate-level replicate positive control for sci-Plex.

One plate's observed test response retrieves the paired other plate's response for the
same drug, against the other test drugs measured on the target plate. This is a
plate-level repeat (different plate, same cell line), not an independent biological
replicate. The two plates use disjoint truth-vehicle cell-ID pools.

The negative control fixes each cross-plate query and permutes candidate truth labels
within each target (plate, context) block. It uses the same shared-permutation and
mutually exclusive win/tie/loss implementation as the primary scorer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trained_stats_v2 import (DEFAULT_TOL, rank_score, similarity, test_only_scores,
                              make_shared_perms, null_from_perms, drug_macro)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth-npz", type=Path, required=True)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--panels", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--figure", type=Path, required=True)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260710)
    args = ap.parse_args()

    z = np.load(args.truth_npz, allow_pickle=True)
    truth = z["truth" if "truth" in z.files else "true"].astype(np.float64)
    meta = pd.read_csv(args.pred_dir / (args.truth_npz.stem + "_metadata.csv"))
    meta["drug_s"] = meta.drug_id.astype(str).str.strip()
    meta["context_s"] = meta.context_id.astype(str).str.strip()
    meta["batch_s"] = meta.batch.astype(str).str.strip()
    panels = {str(k): [int(x) for x in v] for k, v in json.loads(args.panels.read_text()).items()}

    pair_map = {}
    for key, g in meta.groupby(["drug_s", "context_s"]):
        if len(g) != 2:
            raise ValueError(f"expected two plate items for {key}, found {len(g)}")
        a, b = list(g.index)
        if meta.loc[a, "batch_s"] == meta.loc[b, "batch_s"]:
            raise ValueError(f"paired items share a plate for {key}")
        pair_map[a] = b
        pair_map[b] = a

    # Precompute similarity of every query item to every target item in its context.
    sim = {}
    for ctx, g in meta.groupby("context_s"):
        idx = g.index.to_numpy()
        panel = panels[ctx]
        mat = np.empty((len(idx), len(idx)))
        for a, ia in enumerate(idx):
            for b, ib in enumerate(idx):
                mat[a, b] = similarity(truth[ia][panel], truth[ib][panel])
        sim[ctx] = (idx, mat)

    from functools import lru_cache

    @lru_cache(maxsize=None)
    def score_item(i, j):
        ctx = meta.loc[i, "context_s"]
        idx, mat = sim[ctx]
        pos = {v: k for k, v in enumerate(idx)}
        group = meta[(meta.batch_s == meta.loc[i, "batch_s"]) & (meta.context_s == ctx)]
        cand = [k for k in group.index if meta.loc[k, "drug_s"] != meta.loc[i, "drug_s"]]
        own = mat[pos[j], pos[i]]
        return rank_score(own, [mat[pos[j], pos[k]] for k in cand], DEFAULT_TOL)

    observed = [score_item(i, pair_map[i]) for i in range(len(meta))]
    per_item = pd.DataFrame({
        "item_index": np.arange(len(meta)),
        "drug": meta.drug_s.to_numpy(), "context": meta.context_s.to_numpy(),
        "batch": meta.batch_s.to_numpy(),
        "partner_index": [pair_map[i] for i in range(len(meta))],
        "partner_batch": [meta.loc[pair_map[i], "batch_s"] for i in range(len(meta))],
        "n_cells": meta.n_cells.to_numpy(),
        "n_candidates": [len(meta[(meta.batch_s == meta.loc[i, "batch_s"]) & (meta.context_s == meta.loc[i, "context_s"]) & (meta.drug_s != meta.loc[i, "drug_s"])]) for i in range(len(meta))],
        "replicate_score": observed,
    })

    # Every query stays on the paired OTHER plate, including in the null.
    # Permute target labels, never substitute a same-plate truth as query.
    queries = truth[np.asarray([pair_map[i] for i in range(len(meta))])]
    check_observed, groups = test_only_scores(queries, truth, meta, panels)
    np.testing.assert_allclose(check_observed, observed, atol=1e-12, rtol=0)
    perms, permutation_hash = make_shared_perms(groups, args.n_perm, args.seed)
    null_items = null_from_perms(groups, perms, len(meta))
    drug_codes, drug_names = pd.factorize(meta.drug_s, sort=True)
    null = np.asarray([drug_macro(row, drug_codes, len(drug_names)) for row in null_items])

    per_drug = per_item.groupby("drug").replicate_score.mean().reset_index()
    per_context = per_item.groupby("context").replicate_score.mean().reset_index()
    summary = dict(
        n_items=int(len(per_item)), n_pairs=int(len(per_item) // 2), n_drugs=int(per_item.drug.nunique()),
        mean_replicate_score=float(per_item.replicate_score.mean()),
        per_context={r.context: float(r.replicate_score) for r in per_context.itertuples()},
        null_mean=float(null.mean()), null_sd=float(null.std(ddof=1)),
        p_positive=float((1 + np.sum(null >= per_item.replicate_score.mean())) / (len(null) + 1)),
        design="plate-level repeat: same drug/context measured on two different plates; query = other plate's observed response; candidates = other test drugs on the target plate",
        independence_limit="different plates, same cell line and experiment; not an independent biological donor replicate; input/truth vehicle pools are disjoint across plates",
        bidirectional=True,
        null_method="fixed cross-plate queries; target truth-label permutation within (plate, context)",
        n_permutations=args.n_perm, permutation_seed=args.seed,
        permutation_sha256=permutation_hash,
    )
    per_item.to_csv(str(args.out_prefix) + "_per_item.csv", index=False)
    per_drug.to_csv(str(args.out_prefix) + "_per_drug.csv", index=False)
    per_context.to_csv(str(args.out_prefix) + "_per_context.csv", index=False)
    (Path(str(args.out_prefix) + "_summary.json")).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    np.save(str(args.out_prefix) + "_null.npy", null)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.bar(per_drug["drug"], per_drug["replicate_score"], color="#4c72b0")
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.axhline(summary["mean_replicate_score"], color="#c44e52", lw=1.2,
               label=f"mean {summary['mean_replicate_score']:.3f}")
    ax.axhline(summary["null_mean"], color="black", ls=":", lw=1,
               label=f"negative-control null {summary['null_mean']:.3f}")
    ax.set_ylim(0, 1)
    ax.set_ylabel("cross-plate replicate rank accuracy")
    ax.set_title("sci-Plex plate-level replicate positive control")
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    ax.legend(fontsize=7)
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=200, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".pdf"), bbox_inches="tight")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
