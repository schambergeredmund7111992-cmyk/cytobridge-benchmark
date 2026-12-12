#!/usr/bin/env python
"""Synthetic property tests for trained_stats_v2 (implementation checks only).

These tests do not replace the real-data rescoring in stats/.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from trained_stats_v2 import (  # noqa: E402
    DEFAULT_TOL,
    load_pred,
    make_shared_perms,
    null_from_perms,
    rank_score,
    test_only_scores,
    verify_against_targets,
)


def synthetic(m=6, n_genes=20, seed=0):
    rng = np.random.default_rng(seed)
    pred = rng.normal(size=(m, n_genes))
    truth = rng.normal(size=(m, n_genes))
    meta = pd.DataFrame({
        "drug_id": [f"d{i}" for i in range(m)],
        "context_id": ["ctx"] * m,
        "batch": ["plate1"] * m,
    })
    meta["drug_s"] = meta.drug_id
    meta["context_s"] = meta.context_id
    meta["batch_s"] = meta.batch
    meta["key"] = meta.drug_s + "||" + meta.context_s + "||" + meta.batch_s
    panels = {"ctx": list(range(n_genes))}
    return pred, truth, meta, panels


def test_rank_score_boundaries():
    assert rank_score(0.0, [DEFAULT_TOL]) == 0.5, "exact tol must be a tie"
    assert rank_score(0.0, [10 * DEFAULT_TOL]) == 0.0, "below -tol must be a loss"
    assert rank_score(0.0, [-10 * DEFAULT_TOL]) == 1.0, "above tol must be a win"
    assert rank_score(0.0, [DEFAULT_TOL, -2 * DEFAULT_TOL]) == 0.75, "win and tie must be exclusive"
    for own, cand in [(1.0, [0.5, 1.5]), (0.0, [0.0, 0.0])]:
        s = rank_score(own, cand)
        assert 0.0 <= s <= 1.0


def test_constant_prediction_is_half():
    """Constant rows produce zero similarity everywhere -> every pair is a tie."""
    m, n_genes = 6, 20
    pred = np.ones((m, n_genes))
    truth = np.random.default_rng(1).normal(size=(m, n_genes))
    meta = pd.DataFrame({
        "drug_id": [f"d{i}" for i in range(m)], "context_id": ["ctx"] * m,
        "batch": ["plate1"] * m,
    })
    meta["drug_s"] = meta.drug_id
    meta["context_s"] = meta.context_id
    meta["batch_s"] = meta.batch
    item, _ = test_only_scores(pred, truth, meta, {"ctx": list(range(n_genes))})
    assert np.allclose(item, 0.5), item


def test_shared_permutation_and_duplicate_invariance():
    pred, truth, meta, panels = synthetic(m=6, n_genes=20, seed=2)
    item, groups = test_only_scores(pred, truth, meta, panels)
    perms, h1 = make_shared_perms(groups, 200, 123)
    perms2, h2 = make_shared_perms(groups, 200, 123)
    assert h1 == h2
    null1 = null_from_perms(groups, perms, len(item))
    # Five identical copies of one prediction must not strengthen evidence.
    copies = [null_from_perms(groups, perms, len(item)) for _ in range(5)]
    joint_null = np.mean(copies, axis=0)
    assert np.array_equal(joint_null, null1)
    obs = item.mean()
    p1 = (1 + np.sum(null1.mean(1) >= obs)) / (len(null1) + 1)
    p5 = (1 + np.sum(joint_null.mean(1) >= obs)) / (len(joint_null) + 1)
    assert p1 == p5, (p1, p5)


def test_permutation_shape_and_dtype():
    pred, truth, meta, panels = synthetic(m=5, n_genes=10, seed=3)
    _, groups = test_only_scores(pred, truth, meta, panels)
    perms, _ = make_shared_perms(groups, 37, 7)
    (key, p), = perms.items()
    assert p.shape == (37, 5)
    assert sorted(np.unique(p[0]).tolist()) == [0, 1, 2, 3, 4]


def test_gene_order_rejected():
    pred, truth, meta, panels = synthetic(m=4, n_genes=10, seed=4)
    bench = dict(genes=[f"g{i}" for i in range(10)],
                 true=np.zeros((6, 10)),
                 tmeta=pd.DataFrame({"key": [f"d{i}||ctx" for i in range(6)],
                                     "context_s": ["ctx"] * 6}))
    try:
        verify_against_targets(meta, truth, np.array([f"x{i}" for i in range(10)]), bench, "synthetic")
    except ValueError as e:
        assert "gene order" in str(e)
    else:
        raise AssertionError("wrong gene order was not rejected")


def test_truth_target_mismatch_rejected():
    m, n_genes = 6, 10
    rng = np.random.default_rng(5)
    truth = rng.normal(size=(m, n_genes))
    meta = pd.DataFrame({"drug_id": [f"d{i}" for i in range(m)],
                         "context_id": ["ctx"] * m, "batch": ["plate1"] * m})
    for c in ("drug_s", "context_s", "batch_s"):
        meta[c] = meta[c.replace("_s", "_id")] if c == "drug_s" else (meta.context_id if c == "context_s" else meta.batch)
    genes = [f"g{i}" for i in range(n_genes)]
    bench = dict(genes=genes, true=np.zeros((m, n_genes)),
                 tmeta=pd.DataFrame({"key": [f"d{i}||ctx" for i in range(m)],
                                     "context_s": ["ctx"] * m}))
    try:
        verify_against_targets(meta, truth, np.array(genes), bench, "synthetic")
    except ValueError as e:
        assert "embedded truth" in str(e)
    else:
        raise AssertionError("truth/target mismatch was not rejected")


def test_load_pred_gene_width():
    m, n_genes = 4, 10
    rng = np.random.default_rng(6)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model_seed11.npz"
        np.savez(p, pred=rng.normal(size=(m, n_genes)), truth=rng.normal(size=(m, n_genes)),
                 gene_ids=np.array([f"g{i}" for i in range(n_genes)]))
        pd.DataFrame({"drug_id": [f"d{i}" for i in range(m)], "context_id": ["ctx"] * m,
                      "batch": ["plate1"] * m}).to_csv(Path(td) / "model_seed11_metadata.csv", index=False)
        load_pred(p, n_genes)
        try:
            load_pred(p, n_genes + 1)
        except ValueError as e:
            assert "gene width" in str(e)
        else:
            raise AssertionError("wrong gene width was not rejected")


def main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v) and getattr(v, "__module__", None) == __name__]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)} tests passed")


if __name__ == "__main__":
    main()
