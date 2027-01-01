"""Synthetic-data pytest regression suite for existing NeuroDyads controls and helpers.

Covers dependency-light evaluation, summary, manifest, and geometry helpers plus
the permutation generators inside PermutationControls/ (with torch/cebra/mne
stubbed only for the missing modules during import). Requires no private EEG,
EDF, or demographic spreadsheets, no GPU, and no mne/cebra/fooof installation.
"""
from __future__ import annotations

import collections
import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str, monkeypatch=None, stub_names=()):
    """Load a standalone repository script by path, optionally stubbing imports."""
    if monkeypatch is not None:
        for name in stub_names:
            mod = types.ModuleType(name)
            if name == "torch":
                mod.manual_seed = lambda *a, **kw: None
            elif name == "cebra":
                mod.CEBRA = object
                mod.__version__ = "0.0.0-stub"
                for sub in (
                    "cebra.integrations",
                    "cebra.integrations.sklearn",
                    "cebra.integrations.sklearn.metrics",
                ):
                    monkeypatch.setitem(sys.modules, sub, types.ModuleType(sub))
            elif name == "mne":
                mod.set_log_level = lambda *a, **kw: None
            monkeypatch.setitem(sys.modules, name, mod)

    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Dependency-light direct imports
# ---------------------------------------------------------------------------

def test_posthoc_lodo_group_disjoint_and_bounded(monkeypatch):
    mod = _load_script(
        "PermutationControls/run_posthoc_decoder_permutation.py",
        "_test_posthoc_perm",
    )

    rng = np.random.RandomState(0)
    # 6 dyads, 20 samples each: even dyads centered at -5, odd dyads at +5
    dyads = np.repeat(np.arange(6), 20)
    labels = (dyads % 2).astype(np.int64)
    emb = rng.normal(loc=np.where(labels == 0, -5.0, 5.0)[:, None], scale=0.2, size=(len(dyads), 3))

    observed_folds = []
    orig_scaler = mod.StandardScaler
    orig_knn = mod.KNeighborsClassifier

    class SpyScaler:
        def __init__(self):
            self._inner = orig_scaler()
            self._train_groups = None

        def fit(self, X):
            self._train_groups = {row_to_group[tuple(row)] for row in X}
            observed_folds.append(("scaler_fit", self._train_groups))
            self._inner.fit(X)
            return self

        def transform(self, X):
            groups = {row_to_group[tuple(row)] for row in X}
            if groups != self._train_groups:
                observed_folds.append(("scaler_test", groups))
            return self._inner.transform(X)

    class SpyKNN:
        def __init__(self, n_neighbors):
            self._inner = orig_knn(n_neighbors)

        def fit(self, X, y):
            observed_folds.append(("knn_fit", len(X)))
            self._inner.fit(X, y)
            return self

        def predict(self, X):
            observed_folds.append(("knn_pred", len(X)))
            return self._inner.predict(X)

    # Track exact train/test group IDs via raw embedding row lookup (rows are unique).
    row_to_group = {tuple(emb[i]): int(dyads[i]) for i in range(len(emb))}

    monkeypatch.setattr(mod, "StandardScaler", SpyScaler)
    monkeypatch.setattr(mod, "KNeighborsClassifier", SpyKNN)

    acc1 = mod.lodo(emb, labels, dyads, k=5)
    first_pass = list(observed_folds)
    observed_folds.clear()
    acc2 = mod.lodo(emb, labels, dyads, k=5)

    assert acc1 == acc2
    assert acc1 is not None and 0.0 <= acc1 <= 1.0
    assert acc1 == pytest.approx(1.0)

    train_folds = [payload for kind, payload in first_pass if kind == "scaler_fit"]
    test_folds = [payload for kind, payload in first_pass if kind == "scaler_test"]
    knn_fits = [payload for kind, payload in first_pass if kind == "knn_fit"]
    knn_preds = [payload for kind, payload in first_pass if kind == "knn_pred"]
    assert len(train_folds) == len(test_folds) == len(knn_fits) == len(knn_preds) == 6

    seen_heldout = set()
    all_groups = set(range(6))
    for train_groups, test_groups, n_tr, n_te in zip(train_folds, test_folds, knn_fits, knn_preds):
        assert len(test_groups) == 1
        assert train_groups.isdisjoint(test_groups)
        assert train_groups | test_groups == all_groups
        assert n_tr == 100 and n_te == 20
        seen_heldout |= test_groups
    assert seen_heldout == all_groups


def test_posthoc_lodo_returns_none_when_no_valid_folds():
    mod = _load_script(
        "PermutationControls/run_posthoc_decoder_permutation.py",
        "_test_posthoc_perm_empty",
    )
    emb = np.zeros((10, 3), dtype=np.float32)
    labels = np.zeros(10, dtype=np.int64)  # single class -> no valid fold
    dyads = np.array([0] * 5 + [1] * 5, dtype=np.int64)
    assert mod.lodo(emb, labels, dyads, k=5) is None


def test_summarize_permutation_end_to_end(tmp_path, monkeypatch):
    mod = _load_script(
        "PermutationControls/summarize_permutation.py",
        "_test_summarize_perm",
    )

    pdir = tmp_path / "perm_run"
    pdir.mkdir()
    prov = {
        "n_dyads": 4,
        "n_files": 8,
        "n_samples": 400,
        "class_counts": [200, 200],
        "majority_chance": 0.5,
        "cebra_config": {"max_iterations": 100, "model_seed": 0},
    }
    (pdir / "dataset_provenance.json").write_text(json.dumps(prov), encoding="utf-8")

    real_metrics_path = tmp_path / "real_metrics.json"
    real_metrics_path.write_text(
        json.dumps({"final_loss": 6.10, "goodness_of_fit_bits": 0.25}),
        encoding="utf-8",
    )
    real_rescored_path = tmp_path / "real_rescored.json"
    real_rescored_path.write_text(
        json.dumps(
            {
                "metrics": {
                    "knn5_leave_one_dyad_out": 0.70,
                    "knn5_grouped_fixed": 0.65,
                    "silhouette": 0.30,
                    "ks_latitude": 0.20,
                    "ks_longitude": 0.15,
                    "ks_radius": 0.10,
                    "gmm_K2_ARI": 0.40,
                    "gmm_K2_purity": 0.75,
                    "gmm_bestK_by_bic": 2,
                }
            }
        ),
        encoding="utf-8",
    )
    posthoc_path = tmp_path / "posthoc.json"
    posthoc_path.write_text(
        json.dumps(
            {
                "n_perms": 100,
                "real_lodo_knn5": 0.70,
                "null_mean": 0.50,
                "null_std": 0.05,
                "empirical_p": 0.0099,
            }
        ),
        encoding="utf-8",
    )

    # 4 permutations; include exact boundary ties for both higher/lower-is-better
    perm_payloads = [
        {"knn": 0.60, "loss": 6.20, "gof": 0.20, "sil": 0.25},
        {"knn": 0.70, "loss": 6.10, "gof": 0.25, "sil": 0.35},  # exact tie
        {"knn": 0.80, "loss": 6.00, "gof": 0.30, "sil": 0.40},
        {"knn": 0.55, "loss": 6.30, "gof": 0.15, "sil": 0.10},
    ]
    for i, item in enumerate(perm_payloads):
        sub = pdir / f"perm{i}"
        sub.mkdir()
        (sub / "metrics.json").write_text(
            json.dumps(
                {
                    "run": f"perm{i}",
                    "perm_seed": i,
                    "n_dyads_relabelled": 2,
                    "final_loss": item["loss"],
                    "goodness_of_fit_bits": item["gof"],
                    "knn5_leave_one_dyad_out": item["knn"],
                    "knn5_grouped_fixed": item["knn"],
                    "silhouette": item["sil"],
                    "ks_latitude": 0.18,
                    "ks_longitude": 0.12,
                    "ks_radius": 0.09,
                    "gmm_K2_ARI": 0.20,
                    "gmm_K2_purity": 0.60,
                    "gmm_bestK_by_bic": 3,
                }
            ),
            encoding="utf-8",
        )

    out_md = pdir / "permutation_summary.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "summarize_permutation.py",
            "--perm-dir", str(pdir),
            "--real-metrics", str(real_metrics_path),
            "--real-rescored", str(real_rescored_path),
            "--posthoc", str(posthoc_path),
            "--out-md", str(out_md),
        ],
    )
    mod.main()

    summary_csv = pdir / "real_vs_null_summary.csv"
    assert summary_csv.exists()
    assert out_md.exists()

    with open(summary_csv, encoding="utf-8", newline="") as fh:
        by_metric = {row["metric"]: row for row in csv.DictReader(fh)}

    # higher_is_better=True: null values [0.60, 0.70, 0.80, 0.55] >= 0.70 -> count=2
    lodo_row = by_metric["knn5_leave_one_dyad_out"]
    assert int(lodo_row["n_null"]) == 4
    assert int(lodo_row["n_null_beating_real"]) == 2
    assert float(lodo_row["empirical_p"]) == pytest.approx((1 + 2) / (1 + 4))
    assert float(lodo_row["null_mean"]) == pytest.approx(np.mean([0.60, 0.70, 0.80, 0.55]))
    assert float(lodo_row["delta"]) == pytest.approx(0.70 - np.mean([0.60, 0.70, 0.80, 0.55]))
    assert lodo_row["higher_is_better"] == "True"

    # higher_is_better=False: null values [6.20, 6.10, 6.00, 6.30] <= 6.10 -> count=2
    loss_row = by_metric["final_loss"]
    assert int(loss_row["n_null"]) == 4
    assert int(loss_row["n_null_beating_real"]) == 2
    assert float(loss_row["empirical_p"]) == pytest.approx((1 + 2) / (1 + 4))
    assert loss_row["higher_is_better"] == "False"

    md_text = out_md.read_text(encoding="utf-8")
    assert "Secondary control" in md_text
    assert "0.0099" in md_text


def test_gmm_geometry_helpers():
    mod = _load_script(
        "EmbeddingGeometry/analyze_gmm_component_identity.py",
        "_test_gmm_identity",
    )

    # wrap180 edge cases
    wrapped = mod.wrap180(np.array([-360.0, -180.0, -90.0, 0.0, 90.0, 180.0, 360.0, 540.0]))
    assert np.all((wrapped >= -180.0) & (wrapped < 180.0))
    assert wrapped[0] == pytest.approx(0.0)
    assert wrapped[1] == pytest.approx(-180.0)
    assert wrapped[5] == pytest.approx(-180.0)
    assert wrapped[6] == pytest.approx(0.0)
    assert wrapped[7] == pytest.approx(-180.0)

    # largest_gap_cut: points clustered around +/-180 seam, huge empty gap around 0
    seam_lon = np.concatenate([np.linspace(165, 179, 50), np.linspace(-179, -165, 50)])
    cut = mod.largest_gap_cut(seam_lon, nbins=360)
    assert -10.0 <= cut <= 10.0
    unwrapped = mod.unwrap_at(seam_lon, cut)
    assert np.all(np.abs(unwrapped) > 150.0)

    # largest_gap_cut: dense circle with no empty bins still returns valid angle
    dense_lon = np.linspace(-180.0, 179.9, 1000)
    dense_cut = mod.largest_gap_cut(dense_lon, nbins=72)
    assert -180.0 <= dense_cut < 180.0

    # purity & score_against exact identity matching
    y_true = np.array([0, 0, 1, 1, 2, 2])
    cl_perm = np.array([2, 2, 0, 0, 1, 1])  # same partition, relabeled
    assert mod.purity(y_true, cl_perm) == pytest.approx(1.0)
    scores = mod.score_against(cl_perm, y_true, "dyad")
    assert scores["ARI_vs_dyad"] == pytest.approx(1.0)
    assert scores["NMI_vs_dyad"] == pytest.approx(1.0)
    assert scores["homogeneity_vs_dyad"] == pytest.approx(1.0)
    assert scores["completeness_vs_dyad"] == pytest.approx(1.0)
    assert scores["purity_vs_dyad"] == pytest.approx(1.0)

    # purity bounded in [0, 1] for mixed clusters
    cl_mixed = np.array([0, 0, 0, 1, 1, 1])
    y_mixed = np.array([0, 1, 2, 0, 1, 1])
    p = mod.purity(y_mixed, cl_mixed)
    assert 0.0 <= p <= 1.0
    assert p == pytest.approx((1 + 2) / 6)


def test_cross_entropy_3d_load_and_entropy(tmp_path):
    mod = _load_script(
        "EmbeddingGeometry/analyze_cebra_cross_entropy_3d.py",
        "_test_cross_entropy_3d",
    )

    # Standard (n, 3) with NaN and Inf rows filtered out
    raw = np.array(
        [
            [0.0, 0.0, 0.0],
            [np.nan, 1.0, 2.0],
            [1.0, 0.0, 0.0],
            [0.0, np.inf, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-np.inf, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    p_std = tmp_path / "emb.npy"
    np.save(p_std, raw)
    loaded = mod.load_embedding(p_std)
    assert loaded.shape == (4, 3)
    assert np.isfinite(loaded).all()

    # Transposed (3, n) accepted and transposed to (n, 3)
    p_tr = tmp_path / "emb_t.npy"
    np.save(p_tr, np.arange(18, dtype=np.float32).reshape(3, 6))
    loaded_t = mod.load_embedding(p_tr)
    assert loaded_t.shape == (6, 3)

    # Invalid shape rejected
    p_bad = tmp_path / "bad.npy"
    np.save(p_bad, np.zeros((5, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        mod.load_embedding(p_bad)

    # Deterministic, finite, bounded per-point cross-entropy
    rng = np.random.RandomState(42)
    Y = rng.normal(size=(40, 3))
    H1 = mod.per_point_cross_entropy(Y, k=10)
    H2 = mod.per_point_cross_entropy(Y, k=10)
    assert H1.shape == (40,)
    assert np.allclose(H1, H2)
    assert np.isfinite(H1).all()
    assert np.all(H1 >= 0.0)
    assert np.all(H1 <= np.log(10) + 1e-6)

    # k >= n clamps cleanly to n - 1
    H_bigk = mod.per_point_cross_entropy(Y[:6], k=50)
    assert H_bigk.shape == (6,)
    assert np.isfinite(H_bigk).all()
    assert np.all(H_bigk <= np.log(5) + 1e-6)


def test_relabel_manifest_parse_rule_and_summarise():
    mod = _load_script(
        "CEBRAInputs/relabel_manifest_magnitude.py",
        "_test_relabel_manifest",
    )

    assert mod.parse_rule("0,1,2:0;3,4,5:1") == {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    assert mod.parse_rule("0:0;1,2:1;3:2") == {0: 0, 1: 1, 2: 1, 3: 2}
    with pytest.raises(ValueError):
        mod.parse_rule("0,1,2")

    rows = [
        {"dyad_id": "1", "aq_magnitude": "0"},
        {"dyad_id": "1", "aq_magnitude": "0"},
        {"dyad_id": "2", "aq_magnitude": "1"},
        {"dyad_id": "2", "aq_magnitude": "1"},
        {"dyad_id": "3", "aq_magnitude": "1"},
        {"dyad_id": "3", "aq_magnitude": "1"},
    ]
    dy, dy_counts, file_counts = mod.summarise(rows, "aq_magnitude")
    assert dy == {1: 0, 2: 1, 3: 1}
    assert dict(dy_counts) == {0: 1, 1: 2}
    assert dict(file_counts) == {0: 2, 1: 4}


# ---------------------------------------------------------------------------
# 2. Stubbed imports for PermutationControls/ permutation generators
# ---------------------------------------------------------------------------

def test_dyad_aq_permutation_invariants(monkeypatch):
    mod = _load_script(
        "PermutationControls/run_dyad_aq_permutation_control.py",
        "_test_dyad_aq_perm",
        monkeypatch=monkeypatch,
        stub_names=("torch", "cebra"),
    )

    dyad_to_label = {d: (0 if d % 2 == 0 else 1) for d in range(1, 21)}
    p0a = mod.permute_dyad_labels(dyad_to_label, seed=0)
    p0b = mod.permute_dyad_labels(dyad_to_label, seed=0)
    p1 = mod.permute_dyad_labels(dyad_to_label, seed=1)

    assert p0a == p0b
    assert p0a != p1
    assert set(p0a.keys()) == set(dyad_to_label.keys())
    assert sorted(p0a.values()) == sorted(dyad_to_label.values())
    assert all(isinstance(v, int) for v in p0a.values())

    # Expanding to two speaker-first files per dyad keeps within-dyad constancy
    meta = [{"dyad": d, "file": f"d{d}_dir{i}"} for d in dyad_to_label for i in (0, 1)]
    for d in dyad_to_label:
        assigned = {p0a[m["dyad"]] for m in meta if m["dyad"] == d}
        assert len(assigned) == 1


def test_individual_aq_permutation_invariants(monkeypatch):
    mod = _load_script(
        "PermutationControls/run_individual_aq_permutation_control.py",
        "_test_indiv_aq_perm",
        monkeypatch=monkeypatch,
        stub_names=("torch", "cebra", "mne"),
    )

    pid_to_cls = {100 + i: i % 5 for i in range(25)}
    p0a = mod.permute_participant_labels(pid_to_cls, seed=0)
    p0b = mod.permute_participant_labels(pid_to_cls, seed=0)
    p1 = mod.permute_participant_labels(pid_to_cls, seed=1)

    assert p0a == p0b
    assert p0a != p1
    assert set(p0a.keys()) == set(pid_to_cls.keys())
    assert sorted(p0a.values()) == sorted(pid_to_cls.values())

    # Both speak and listen recordings of a participant share one permuted label
    meta = [{"pid": pid, "role": r} for pid in pid_to_cls for r in ("speak", "listen")]
    for pid in pid_to_cls:
        assigned = {p0a[m["pid"]] for m in meta if m["pid"] == pid}
        assert len(assigned) == 1


def test_individual_gender_permutation_invariants(monkeypatch):
    mod = _load_script(
        "PermutationControls/run_individual_gender_permutation_control.py",
        "_test_indiv_gender_perm",
        monkeypatch=monkeypatch,
        stub_names=("torch", "cebra", "mne"),
    )

    # Mirror the repo's 15 M / 53 F participant cohort
    ppl = list(range(1, 69))
    gender_by_p = {p: (0 if p <= 15 else 1) for p in ppl}
    p0a = mod.permute_gender_between_participants(ppl, gender_by_p, seed=0)
    p0b = mod.permute_gender_between_participants(ppl, gender_by_p, seed=0)
    p1 = mod.permute_gender_between_participants(ppl, gender_by_p, seed=1)

    assert p0a == p0b
    assert p0a != p1
    assert set(p0a.keys()) == set(ppl)
    assert collections.Counter(p0a.values()) == collections.Counter(gender_by_p.values())
    assert collections.Counter(p0a.values()) == {0: 15, 1: 53}

    # All 3 recordings (speak/listen/rest) of a participant share one permuted label
    meta = [{"pid": p, "state": s} for p in ppl for s in ("speak", "listen", "rest")]
    for p in ppl:
        assigned = {p0a[m["pid"]] for m in meta if m["pid"] == p}
        assert len(assigned) == 1


def test_state_permutation_bijection_and_invariants(monkeypatch):
    mod = _load_script(
        "PermutationControls/run_state_permutation_control.py",
        "_test_state_perm",
        monkeypatch=monkeypatch,
        stub_names=("torch", "cebra", "mne"),
    )

    ppl = list(range(1, 21))
    states = {"speak", "listen", "rest"}
    p0a = mod.permute_state_labels_within_participant(ppl, seed=0)
    p0b = mod.permute_state_labels_within_participant(ppl, seed=0)
    p1 = mod.permute_state_labels_within_participant(ppl, seed=1)

    assert p0a == p0b
    assert p0a != p1
    assert set(p0a.keys()) == set(ppl)

    global_counts = collections.Counter()
    for p in ppl:
        mapping = p0a[p]
        # Each participant's state map must be a bijection on {speak, listen, rest}
        assert set(mapping.keys()) == states
        assert set(mapping.values()) == states
        global_counts.update(mapping.values())

    # Global class counts preserved exactly
    assert dict(global_counts) == {s: len(ppl) for s in states}
