#!/usr/bin/env python
"""Corrected test-only scoring for the human-only sci-Plex and Tahoe v4 protocols.

Fixes relative to the 2026-11-03 `trained_stats.py`:
  B1  one legal label permutation per round shared by every training seed;
      seed statistics are averaged within the round before forming the joint null.
  B2  observed and null use one mutually exclusive win/tie/loss rule with a
      frozen absolute tolerance (default 1e-12); float64 similarities.
  B3  predictions are aligned with the independent benchmark test targets and
      metadata, not only with each other's embedded truth.
  B4  no hard-coded plate; group keys come from the real metadata.
  C   the drug bootstrap is explicitly conditional on the frozen candidate pool
      and the frozen training instances.

The fit-candidate sensitivity is optional and uses the same scoring function.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = [11, 23, 42, 67, 101]
DEFAULT_TOL = 1e-12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def similarity(a, b) -> float:
    """Pearson correlation in float64; constant/zero vectors score 0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(np.dot(a, b) / den, -1.0, 1.0)) if den >= 1e-12 else 0.0


def rank_score(own: float, cand, tol: float = DEFAULT_TOL) -> float:
    """Pairwise rank accuracy with mutually exclusive win/tie/loss.

    win  = own - cand >  tol
    tie  = |own - cand| <= tol
    loss = own - cand < -tol
    score = mean(win + 0.5 * tie) in [0, 1].
    """
    diff = np.asarray(own, dtype=np.float64) - np.asarray(cand, dtype=np.float64)
    win = diff > tol
    tie = np.abs(diff) <= tol
    loss = diff < -tol
    if not np.all(win | tie | loss):
        raise ValueError("win/tie/loss are not exhaustive")
    if np.any(win & tie) or np.any(win & loss) or np.any(tie & loss):
        raise ValueError("win/tie/loss are not mutually exclusive")
    return float(np.mean(win.astype(np.float64) + 0.5 * tie.astype(np.float64)))


def load_pred(path: Path, n_genes: int, order_keys=None):
    z = np.load(path, allow_pickle=True)
    pred, truth = z["pred"], z["truth"]
    gene = np.asarray(z["gene_ids"]).astype(str)
    if gene.shape != (n_genes,):
        raise ValueError(f"{path.name}: gene width {gene.shape} != {n_genes}")
    meta = pd.read_csv(path.with_name(path.stem + "_metadata.csv"))
    meta["drug_s"] = meta.drug_id.astype(str).str.strip()
    meta["context_s"] = meta.context_id.astype(str).str.strip()
    meta["batch_s"] = meta.batch.astype(str).str.strip()
    meta["key"] = meta.drug_s + "||" + meta.context_s + "||" + meta.batch_s
    if order_keys is not None:
        if set(meta.key) != set(order_keys) or len(meta) != len(order_keys):
            raise ValueError(f"{path.name}: key set mismatch")
        pos = {k: i for i, k in enumerate(meta.key)}
        order = np.asarray([pos[k] for k in order_keys], dtype=int)
        pred, truth, meta = pred[order], truth[order], meta.iloc[order].reset_index(drop=True)
    if pred.shape != truth.shape or pred.shape[1] != n_genes:
        raise ValueError(f"{path.name}: invalid shapes {pred.shape}/{truth.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError(f"{path.name}: non-finite values")
    return pred.astype(np.float64), truth.astype(np.float64), meta, gene


def load_benchmark(bench: Path):
    genes = [line.strip() for line in (bench / "gene_order.txt").read_text().splitlines() if line.strip()]
    targets = np.load(bench / "test_targets.npz", allow_pickle=True)
    true = np.asarray(targets["true"], dtype=np.float64)
    tgene = np.asarray(targets["gene_ids"]).astype(str)
    tmeta = pd.read_csv(bench / "test_targets_metadata.csv")
    tmeta["drug_s"] = tmeta.drug_id.astype(str).str.strip()
    tmeta["context_s"] = tmeta.context_id.astype(str).str.strip()
    tmeta["key"] = tmeta.drug_s + "||" + tmeta.context_s
    if not np.array_equal(tgene, np.asarray(genes)):
        raise ValueError("test_targets gene_ids != gene_order.txt")
    result = dict(genes=genes, true=true, tmeta=tmeta)
    if (bench / "test_item_targets.npz").exists():
        item = np.load(bench / "test_item_targets.npz", allow_pickle=True)
        imeta = pd.read_csv(bench / "test_item_targets_metadata.csv")
        if not np.array_equal(np.asarray(item["gene_ids"]).astype(str), np.asarray(genes)):
            raise ValueError("independent item target gene order mismatch")
        imeta["key"] = (imeta.drug_id.astype(str).str.strip() + "||" +
                        imeta.context_id.astype(str) + "||" + imeta.batch.astype(str))
        if imeta.key.duplicated().any():
            raise ValueError("duplicate independent item keys")
        result["item_true"] = np.asarray(item["true"], dtype=np.float64)
        result["item_meta"] = imeta
    return result


def verify_against_targets(meta, truth, gene, bench, label):
    """Independent benchmark alignment for one prediction file."""
    if not np.array_equal(gene, np.asarray(bench["genes"])):
        raise ValueError(f"{label}: gene order != benchmark gene_order.txt")
    meta = meta.copy()
    meta["pair_key"] = meta.drug_s + "||" + meta.context_s
    pairs = meta.groupby("pair_key").size()
    tmeta = bench["tmeta"]
    missing = sorted(set(pairs.index) - set(tmeta.key))
    if missing:
        raise ValueError(f"{label}: keys absent from independent targets: {missing[:5]}")
    if len(pairs) != len(tmeta):
        raise ValueError(f"{label}: {len(pairs)} item pairs != {len(tmeta)} target rows")
    tpos = {k: i for i, k in enumerate(tmeta.key)}
    strict = bool((pairs == 1).all())
    report = dict(model_file=label, n_item_pairs=int(len(pairs)),
                  items_per_pair=sorted(set(int(x) for x in pairs.unique())),
                  strict_item_truth_check=strict,
                  target_keys_missing=int(len(missing)))
    if strict:
        diffs = []
        for i, row in meta.reset_index(drop=True).iterrows():
            j = tpos[row.pair_key]
            diffs.append(float(np.max(np.abs(truth[i] - bench["true"][j]))))
        report["truth_max_abs_diff"] = float(max(diffs))
        if report["truth_max_abs_diff"] > 1e-5:
            raise ValueError(f"{label}: embedded truth != independent target ({report['truth_max_abs_diff']})")
    else:
        # Plate-level item truth is not the pair-level target; report the gap
        # as a design fact instead of silently equating the two.
        diffs = []
        for key, group in meta.groupby("pair_key"):
            j = tpos[key]
            target = bench["true"][j]
            for i in group.index:
                diffs.append(float(np.max(np.abs(truth[i] - target))))
        report["item_truth_vs_pair_target_median_maxabs"] = float(np.median(diffs))
        report["item_truth_vs_pair_target_max_maxabs"] = float(np.max(diffs))
    if "item_true" in bench:
        imeta = bench["item_meta"]
        keys = list(meta.drug_s + "||" + meta.context_s + "||" + meta.batch_s)
        if len(keys) != len(imeta) or set(keys) != set(imeta.key):
            raise ValueError(f"{label}: independent item key mismatch")
        ipos = {k: i for i, k in enumerate(imeta.key)}
        order = [ipos[k] for k in keys]
        maxdiff = float(np.max(np.abs(truth - bench["item_true"][order])))
        if maxdiff > 1e-5:
            raise ValueError(f"{label}: truth != independent plate-item target ({maxdiff})")
        for col in ("n_cells", "treatment_ids_sha256", "input_control_ids_sha256"):
            if col in meta and col in imeta:
                a = meta[col].astype(str).to_numpy()
                b = imeta.iloc[order][col].astype(str).to_numpy()
                if not np.array_equal(a, b):
                    raise ValueError(f"{label}: independent item metadata mismatch {col}")
        report["independent_plate_item_truth_check"] = True
        report["independent_plate_item_truth_max_abs_diff"] = maxdiff
    return report


def test_only_scores(pred, truth, meta, panels, tol=DEFAULT_TOL):
    n = len(meta)
    item = np.full(n, np.nan)
    groups = {}
    for (batch, ctx), idx in meta.groupby(["batch_s", "context_s"], sort=False).indices.items():
        idx = np.asarray(list(idx), dtype=int)
        m = len(idx)
        if m < 3:
            raise ValueError(f"candidate pool too small for {(batch, ctx)}: m={m}")
        panel = panels[str(ctx)]
        s = np.empty((m, m), dtype=np.float64)
        for a, i in enumerate(idx):
            for b, j in enumerate(idx):
                s[a, b] = similarity(pred[i][panel], truth[j][panel])
        groups[(str(batch), str(ctx))] = (idx, s)
        for a, i in enumerate(idx):
            mask = np.ones(m, dtype=bool)
            mask[a] = False
            item[i] = rank_score(s[a, a], s[a, mask], tol)
    if np.isnan(item).any():
        raise ValueError("test-only candidate pool missing for some item")
    return item, groups


def make_shared_perms(groups, n_perm, seed):
    """One permutation per (round, group), shared by every model/seed."""
    rng = np.random.default_rng(seed)
    perms = {}
    for key, (idx, _s) in groups.items():
        m = len(idx)
        perms[key] = np.stack([rng.permutation(m) for _ in range(n_perm)])
    h = hashlib.sha256()
    for key in sorted(perms):
        h.update((key[0] + "||" + key[1]).encode())
        h.update(perms[key].astype(np.int16).tobytes())
    return perms, h.hexdigest()


def null_from_perms(groups, perms, n_items, tol=DEFAULT_TOL):
    """Item scores under the shared label permutations; shape (B, n_items)."""
    n_perm = len(next(iter(perms.values())))
    out = np.empty((n_perm, n_items), dtype=np.float64)
    for key, (idx, s) in groups.items():
        p = perms[key]
        m = len(idx)
        own = s[np.arange(m)[None, :], p]                 # (B, m)
        cand = np.transpose(s[:, p], (1, 0, 2))           # (B, m, m)
        diff = own[:, :, None] - cand
        win = diff > tol
        tie = np.abs(diff) <= tol
        loss = diff < -tol
        if not np.all(win | tie | loss):
            raise ValueError("null win/tie/loss are not exhaustive")
        valid = ~np.eye(m, dtype=bool)
        out[:, idx] = np.where(valid[None, :, :],
                               win.astype(np.float64) + 0.5 * tie.astype(np.float64),
                               0.0).sum(axis=2) / (m - 1)
    return out


def drug_macro(acc, drug_codes, ndrugs):
    sums = np.bincount(drug_codes, weights=acc, minlength=ndrugs)
    counts = np.bincount(drug_codes, minlength=ndrugs)
    return float(np.mean(sums / counts))


def fit_candidate_scores(pred, truth, meta, fit_truth, fit_meta, panels, tol=DEFAULT_TOL):
    """Optional fit-pool candidate sensitivity, using the real fit metadata keys."""
    fit_meta = fit_meta.copy()
    fit_meta["drug_s"] = fit_meta.drug_id.astype(str).str.strip()
    if "batch" in fit_meta.columns and fit_meta.batch.notna().any():
        fit_meta["batch_s"] = fit_meta.batch.astype(str).str.strip()
        batch_source = "fit_targets_metadata.batch"
    else:
        fit_meta["batch_s"] = "all"
        batch_source = "missing batch column; grouped by context only (recorded)"
    fit_meta["context_s"] = fit_meta.context_id.astype(str).str.strip()
    by = {k: np.asarray(v, dtype=int) for k, v in fit_meta.groupby(["batch_s", "context_s"]).indices.items()}
    out = np.full(len(meta), np.nan)
    for i, r in meta.iterrows():
        key = (str(r.batch_s), str(r.context_s))
        cand = [j for j in by.get(key, []) if str(fit_meta.iloc[j].drug_s) != str(r.drug_s)]
        if len(cand) < 2:
            raise ValueError(f"fit candidate pool too small for {key}")
        panel = panels[str(r.context_s)]
        scores = [similarity(pred[i][panel], truth[i][panel])] + [
            similarity(pred[i][panel], fit_truth[j][panel]) for j in cand]
        out[i] = rank_score(scores[0], scores[1:], tol)
    return out, batch_source


def discover_models(pred_dir: Path):
    def seeded(prefix):
        found = {}
        for p in sorted(pred_dir.glob(f"{prefix}_seed*.npz")):
            m = re.search(r"_seed(\d+)\.npz$", p.name)
            if m:
                found[int(m.group(1))] = p
        return found

    full = seeded("cytobridge_full")
    trained = seeded("trained_random")
    random_name = "trained_random"
    if not trained:
        trained = seeded("random_token")
        random_name = "random_token"
    if not full or not trained:
        raise FileNotFoundError("expected cytobridge_full_seed*.npz and trained_random/random_token_seed*.npz")
    models = [("cytobridge_full", full, True), (random_name, trained, True)]
    for name in ("ridge", "contextmean"):
        p = pred_dir / f"{name}.npz"
        if p.exists():
            models.append((name, {None: p}, False))
    for name in ("chemcpa", "biolord"):
        found = seeded(name)
        if found:
            models.append((name, found, True))
    return models


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--panels", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--n-perm", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20260710)
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    ap.add_argument("--fit-candidate", action="store_true")
    args = ap.parse_args()

    bench = load_benchmark(args.benchmark)
    n_genes = len(bench["genes"])
    panels = {str(k): [int(x) for x in v] for k, v in json.loads(args.panels.read_text()).items()}
    for ctx, panel in panels.items():
        if min(panel) < 0 or max(panel) >= n_genes or len(set(panel)) != len(panel):
            raise ValueError(f"invalid panel for {ctx}")
    if set(panels) != set(bench["tmeta"].context_s.unique()):
        raise ValueError("panel keys != benchmark contexts")

    models = discover_models(args.pred_dir)
    ref_model, ref_files, _ = models[0]
    ref_path = ref_files[min(ref_files)]
    ref_pred, ref_truth, ref_meta, ref_gene = load_pred(ref_path, n_genes)
    if not np.array_equal(ref_gene, np.asarray(bench["genes"])):
        raise ValueError("reference prediction gene order != gene_order.txt")
    order_keys = list(ref_meta.key)

    data = {}
    target_reports = []
    const_stats = []
    for model, files, is_seeded in models:
        for seed in (SEEDS if is_seeded else [None]):
            if is_seeded and seed not in files:
                raise FileNotFoundError(f"{model}: missing seed {seed}")
            path = files[seed]
            pred, truth, meta, gene = load_pred(path, n_genes, order_keys)
            if not np.array_equal(gene, ref_gene):
                raise ValueError(f"{path.name}: gene order mismatch")
            for col in ("drug_s", "context_s", "batch_s"):
                if not np.array_equal(meta[col].to_numpy(), ref_meta[col].to_numpy()):
                    raise ValueError(f"{path.name}: metadata mismatch {col}")
            key = (model, seed)
            data[key] = (pred, truth, meta)
            target_reports.append(verify_against_targets(meta, truth, gene, bench, path.name))
            const_stats.append(dict(
                model=model, seed=seed if seed is not None else "NA_single",
                const_pred_rows=int(np.sum(np.std(pred, axis=1) < 1e-12)),
                const_truth_rows=int(np.sum(np.std(truth, axis=1) < 1e-12))))

    drug_codes, drug_names = pd.factorize(ref_meta.drug_s, sort=True)
    ndrugs = len(drug_names)

    observed = {}
    groups_by_key = {}
    for key, (pred, truth, meta) in data.items():
        item, groups = test_only_scores(pred, truth, meta, panels, args.tol)
        observed[key] = (item, drug_macro(item, drug_codes, ndrugs), groups)
        groups_by_key[key] = groups
    ref_groups = groups_by_key[(ref_model, min(ref_files))]
    if ref_groups is None:
        raise ValueError("reference groups missing")
    for key, groups in groups_by_key.items():
        if set(groups) != set(ref_groups):
            raise ValueError(f"{key}: group keys differ from reference")
        for g in groups:
            if len(groups[g][0]) != len(ref_groups[g][0]):
                raise ValueError(f"{key}: group size differs for {g}")

    perms, perms_hash = make_shared_perms(ref_groups, args.n_perm, args.seed)
    null = {}
    for key, (item, obs, groups) in observed.items():
        null[key] = null_from_perms(groups, perms, len(item), args.tol)

    records, per_item_rows, per_drug_rows = [], [], []
    for model, files, is_seeded in models:
        for seed in (SEEDS if is_seeded else [None]):
            key = (model, seed)
            item, obs, groups = observed[key]
            nd = np.array([drug_macro(null[key][j], drug_codes, ndrugs)
                           for j in range(args.n_perm)])
            item_macro = float(item.mean())
            ni = null[key].mean(axis=1)
            records.append(dict(model=model, seed=seed if seed is not None else "NA_single",
                                item_macro=item_macro, drug_macro=obs,
                                null_item_mean=float(ni.mean()), null_drug_mean=float(nd.mean()),
                                null_drug_sd=float(nd.std(ddof=1)),
                                p_item=float((1 + np.sum(ni >= item_macro)) / (args.n_perm + 1)),
                                p_drug=float((1 + np.sum(nd >= obs)) / (args.n_perm + 1)),
                                n_items=len(item), n_drugs=ndrugs, n_genes=n_genes,
                                n_panel_min=min(len(v) for v in panels.values()),
                                n_panel_max=max(len(v) for v in panels.values())))
            for i in range(len(item)):
                per_item_rows.append(dict(model=model, seed=seed if seed is not None else "NA_single",
                                          item_index=i, drug=drug_names[drug_codes[i]],
                                          context=ref_meta.context_s.iloc[i],
                                          batch=ref_meta.batch_s.iloc[i], score=float(item[i])))
            for d_i, d_name in enumerate(drug_names):
                per_drug_rows.append(dict(model=model, seed=seed if seed is not None else "NA_single",
                                          drug=d_name, test_only_acc=float(np.mean(item[drug_codes == d_i]))))
            print(model, seed, "drug_macro", round(obs, 6), "p_drug", records[-1]["p_drug"], flush=True)

    per_seed = pd.DataFrame(records)
    per_item = pd.DataFrame(per_item_rows)
    per_drug = pd.DataFrame(per_drug_rows)

    rng = np.random.default_rng(args.seed)
    boot_idx = rng.integers(0, ndrugs, size=(args.n_perm, ndrugs))
    summary, model_drug = [], {}
    for model, files, is_seeded in models:
        labels = SEEDS if is_seeded else ["NA_single"]
        vals = np.stack([per_drug[(per_drug.model == model) & (per_drug.seed == s)]
                         .set_index("drug").test_only_acc.reindex(drug_names).to_numpy()
                         for s in labels])
        mean_by_drug = vals.mean(axis=0)
        boot = mean_by_drug[boot_idx].mean(axis=1)
        model_drug[model] = mean_by_drug
        seed_obs = np.array([observed[(model, s)][1] for s in (SEEDS if is_seeded else [None])])
        seed_null = np.stack([np.array([drug_macro(null[(model, s)][j], drug_codes, ndrugs)
                                        for j in range(args.n_perm)])
                              for s in (SEEDS if is_seeded else [None])])
        joint_null = seed_null.mean(axis=0)
        summary.append(dict(model=model, mean_drug_macro=float(mean_by_drug.mean()),
                            drug_ci_low=float(np.quantile(boot, .025)),
                            drug_ci_high=float(np.quantile(boot, .975)),
                            seed_sd=(float(seed_obs.std(ddof=1)) if is_seeded else None),
                            null_mean_joint=float(joint_null.mean()),
                            null_sd_joint=float(joint_null.std(ddof=1)),
                            p_drug_joint=float((1 + np.sum(joint_null >= mean_by_drug.mean())) / (args.n_perm + 1)),
                            n_seeds=len(labels), deterministic_single_fit=not is_seeded,
                            n_drugs=ndrugs, n_genes=n_genes,
                            n_panel_min=min(len(v) for v in panels.values()),
                            n_panel_max=max(len(v) for v in panels.values())))
    summary = pd.DataFrame(summary)

    seeded_models = {name for name, _files, is_seeded in models if is_seeded}

    def matrix(model):
        if model in seeded_models:
            return np.stack([per_drug[(per_drug.model == model) & (per_drug.seed == s)]
                             .set_index("drug").test_only_acc.reindex(drug_names).to_numpy()
                             for s in SEEDS])
        return model_drug[model][None, :]

    pairs = []
    for i, a in enumerate([m[0] for m in models]):
        for b in [m[0] for m in models][i + 1:]:
            va, vb = matrix(a), matrix(b)
            if va.shape[0] > 1 and vb.shape[0] > 1:
                d_mean = (va - vb).mean(axis=0)
                seed_sd = float((va - vb).mean(axis=1).std(ddof=1))
                note = "seed-number paired, five seeds each; mean over seeds"
            else:
                d_mean = va.mean(axis=0) - vb.mean(axis=0)
                seed_sd = float("nan")
                note = "five-seed mean vs single fit" if (va.shape[0] > 1) != (vb.shape[0] > 1) else "single fits"
            boot = d_mean[boot_idx].mean(axis=1)
            pairs.append(dict(comparison=f"{a} - {b}", mean=float(d_mean.mean()),
                              ci_low=float(np.quantile(boot, .025)),
                              ci_high=float(np.quantile(boot, .975)), seed_sd=seed_sd,
                              fraction_drugs_positive=float(np.mean(d_mean > args.tol)),
                              n_drugs=ndrugs, pairing=note))
    paired = pd.DataFrame(pairs)

    # Table 3 style positive-drug counts under the same tol rule.
    table3 = []
    for a, b in [("cytobridge_full", "trained_random"), ("cytobridge_full", "random_token"),
                 ("cytobridge_full", "ridge"), ("cytobridge_full", "contextmean")]:
        names = [m[0] for m in models]
        if a not in names or b not in names:
            continue
        delta = matrix(a).mean(axis=0) - matrix(b).mean(axis=0)
        table3.append(dict(comparison=f"{a} - {b}",
                           positive_drugs=int(np.sum(delta > args.tol)),
                           ties=int(np.sum(np.abs(delta) <= args.tol)),
                           losses=int(np.sum(delta < -args.tol)),
                           n_drugs=ndrugs, mean_delta=float(delta.mean()),
                           min_abs_tie=float(np.min(np.abs(delta[np.abs(delta) <= args.tol]))) if np.any(np.abs(delta) <= args.tol) else None))
    table3 = pd.DataFrame(table3)

    out = args.out_prefix
    out.parent.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(str(out) + "_per_seed.csv", index=False)
    per_item.to_csv(str(out) + "_per_item.csv", index=False)
    per_drug.to_csv(str(out) + "_per_drug.csv", index=False)
    summary.to_csv(str(out) + "_summary.csv", index=False)
    paired.to_csv(str(out) + "_paired_summary.csv", index=False)
    if len(table3):
        table3.to_csv(str(out) + "_table3_positive.csv", index=False)
    np.savez_compressed(str(out) + "_null.npz",
                        **{f"{m}__{s if s is not None else 'single'}": null[(m, s)]
                           for m, files, is_seeded in models
                           for s in (SEEDS if is_seeded else [None])})

    checks = dict(
        scorer="trained_stats_v2.py", tol=args.tol,
        endpoint="within (batch, context) test-only drug-macro rank accuracy",
        shared_permutations=dict(n_perm=args.n_perm, seed=args.seed, hash=perms_hash,
                                 rule="one permutation per round per group shared by all models and seeds; seed statistics averaged within round"),
        p_rule="p=(1+#null>=obs)/(B+1); no extra comparison tolerance",
        bootstrap="fixed candidate pool and fixed trained instances; resample the 24/14 drug means with common indices (conditional interval)",
        fit_candidate=bool(args.fit_candidate),
        n_genes=n_genes, n_items=len(ref_meta), n_drugs=ndrugs, seeds=SEEDS,
        panels=str(args.panels), panel_sizes={k: len(v) for k, v in panels.items()},
        gene_order_sha256=sha256(args.benchmark / "gene_order.txt"),
        gene_order_content_sha256=hashlib.sha256(("\n".join(bench["genes"]) + "\n").encode()).hexdigest(),
        target_checks=target_reports, constant_vector_rows=const_stats,
        input_hashes={**{p.name: sha256(p) for p in sorted(args.pred_dir.glob("*.npz"))},
                      "test_targets": sha256(args.benchmark / "test_targets.npz"),
                      "test_targets_metadata": sha256(args.benchmark / "test_targets_metadata.csv"),
                      "gene_order": sha256(args.benchmark / "gene_order.txt"),
                      "panels": sha256(args.panels)},
        caveats=[
            "multi-item pairs in sci-Plex have plate-level item truth; independent targets are pair-level and are not equated silently",
            "single-fit baselines keep one fit; they are not replicated across training seeds",
            "pairwise model comparisons are an exploratory family without multiplicity correction",
        ],
    )
    (Path(str(out) + "_checks.json")).write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")
    print("\n=== summary ===")
    print(summary.to_string(index=False))
    print("\n=== paired ===")
    print(paired.to_string(index=False))
    print("\n=== table3 ===")
    print(table3.to_string(index=False) if len(table3) else "n/a")


if __name__ == "__main__":
    main()
