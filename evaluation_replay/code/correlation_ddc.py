#!/usr/bin/env python
"""Same-prediction, same-panel matched correlation versus DDC.

Primary correlation: Spearman on the frozen context panel (500 genes), one value per
plate item, then a drug-level macro mean. Pearson is reported alongside. DDC is the
corrected test-only per-item score from trained_stats_v2.py.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def corr_pair(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan"), float("nan")
    return float(pearsonr(a, b).statistic), float(spearmanr(a, b).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--panels", type=Path, required=True)
    ap.add_argument("--ddc-per-item", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--figure", type=Path, required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    panels = {str(k): [int(x) for x in v] for k, v in json.loads(args.panels.read_text()).items()}
    rows = []
    for npz in sorted(glob.glob(str(args.pred_dir / "*.npz"))):
        p = Path(npz)
        if "fit_plate" in p.name:
            continue
        z = np.load(p, allow_pickle=True)
        if "pred" not in z.files or "truth" not in z.files:
            continue
        pred, truth = z["pred"].astype(np.float64), z["truth"].astype(np.float64)
        meta = pd.read_csv(p.with_name(p.stem + "_metadata.csv"))
        if "seed" in p.stem:
            seed = int(p.stem.split("seed")[-1])
        else:
            seed = "NA_single"
        model = p.stem.split("_seed")[0] if "_seed" in p.stem else p.stem
        for i, r in meta.iterrows():
            panel = panels[str(r.context_id)]
            pr, sr = corr_pair(pred[i][panel], truth[i][panel])
            rows.append(dict(model=model, seed=seed, item_index=i,
                             drug=str(r.drug_id).strip(), context=str(r.context_id),
                             batch=str(r.batch), pearson=pr, spearman=sr))
    corr = pd.DataFrame(rows)

    ddc = pd.read_csv(args.ddc_per_item)
    ddc["seed_key"] = ddc["seed"].astype(str)
    corr["seed_key"] = corr["seed"].astype(str)
    merged = corr.merge(ddc[["model", "seed_key", "item_index", "score"]],
                        on=["model", "seed_key", "item_index"], how="inner", suffixes=("", "_ddc"))
    if len(merged) != len(corr):
        raise ValueError(f"DDC merge lost rows: {len(corr)} -> {len(merged)}")
    merged["ddc"] = merged["score"]

    per_drug = (merged.groupby(["model", "seed_key", "drug"])
                .agg(pearson=("pearson", "mean"), spearman=("spearman", "mean"),
                     ddc=("ddc", "mean"), n_items=("ddc", "size")).reset_index())
    per_seed = (per_drug.groupby(["model", "seed_key"])
                .agg(mean_pearson=("pearson", "mean"), mean_spearman=("spearman", "mean"),
                     ddc=("ddc", "mean"), n_drugs=("ddc", "size")).reset_index())
    summary = (per_seed.groupby("model")
               .agg(mean_pearson=("mean_pearson", "mean"),
                    mean_spearman=("mean_spearman", "mean"), ddc=("ddc", "mean"),
                    n_seeds=("seed_key", "nunique"), n_drugs=("n_drugs", "max")).reset_index())

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(str(args.out_prefix) + "_per_item.csv", index=False)
    per_drug.to_csv(str(args.out_prefix) + "_per_drug.csv", index=False)
    per_seed.to_csv(str(args.out_prefix) + "_per_seed.csv", index=False)
    summary.to_csv(str(args.out_prefix) + "_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    colors = {"cytobridge_full": "#1f77b4", "trained_random": "#d62728",
              "random_token": "#d62728", "ridge": "#2ca02c", "contextmean": "#9467bd"}
    for model, g in per_drug.groupby("model"):
        ax.scatter(g["spearman"], g["ddc"], s=14, alpha=0.35, color=colors.get(model, "gray"),
                   label=f"{model} (per drug)")
        s = summary[summary.model == model].iloc[0]
        ax.scatter([s["mean_spearman"]], [s["ddc"]], s=120, marker="D",
                   color=colors.get(model, "gray"), edgecolor="black", zorder=5)
    ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("Matched prediction–truth Spearman (500-gene panel, drug macro)")
    ax.set_ylabel("DDC (test-only drug-macro rank accuracy)")
    ax.set_title(args.title or "Correlation vs DDC")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=200, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(summary.to_string(index=False))
    print("\nNaN correlations:", int(merged[["pearson", "spearman"]].isna().sum().sum()))


if __name__ == "__main__":
    main()
