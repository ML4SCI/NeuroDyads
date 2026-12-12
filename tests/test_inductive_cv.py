"""
tests/test_inductive_cv.py
==========================
Automated test suite for strictly inductive grouped cross-validation
(``CEBRATraining/inductive_cv.py`` and ``CEBRATraining/run_inductive_cv.py``).

Covers:
  1. Filename parsing & alphanumeric participant ID support (e.g. Dyad 18 ``59a``/``59b``).
  2. Manifest loading (binary AQ magnitude, six-class |dAQ| with --drop-daq, flagged exclusion).
  3. EDF state loading (when mne + edfio are installed), including uniform-sfreq enforcement.
  4. Strict zero-leakage guarantees:
       - group-disjoint splits across logo / group_kfold / stratified_group_kfold,
       - fold-local channel scaling (test group never leaks into mean/std),
       - audit spy encoder verifying zero test-group data ever reaches ``fit()``.
  5. Controlled scientific benchmark:
       - identity-confound regime exposes inflated transductive accuracy vs near-chance inductive LODO,
       - shared-signal regime confirms inductive generalization to unseen dyads.
  6. Multi-seed stability, out-of-sample embedding consistency (R^2), pairwise binary decoding,
     recording/group majority vote, and fold-level checkpoint/resume idempotency.
  7. ``CEBRAEncoder`` adapter verification with a mocked ``cebra`` module.
  8. End-to-end CLI subprocess execution (``--help``, ``--dry-run``, full run + plots).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parents[1]
CEBRA_TRAINING_DIR = REPO_ROOT / "CEBRATraining"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(CEBRA_TRAINING_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import inductive_cv as icv  # noqa: E402
from synthetic_data import (  # noqa: E402
    generate_synthetic_eeg,
    write_synthetic_dyad_manifest_dataset,
    write_synthetic_state_edf_dataset,
)

HAS_MNE_EDF = (
    importlib.util.find_spec("mne") is not None
    and (
        importlib.util.find_spec("edfio") is not None
        or importlib.util.find_spec("pyedflib") is not None
    )
)


# ---------------------------------------------------------------------------
# Helper encoders for leakage & confound testing
# ---------------------------------------------------------------------------

class SupervisedProjectionEncoder:
    """Fast supervised encoder mimicking a high-capacity supervised embedding.

    Maps input channels directly onto a supervised 3D latent space trained on
    ``(X, y)`` via Ridge regression (so it can exploit dyad-specific spatial
    fingerprints when trained transductively on all dyads, just like supervised
    CEBRA under dyad-constant labels).
    """

    def __init__(self, output_dimension: int = 3, seed: int = 0) -> None:
        self.output_dimension = output_dimension
        self.seed = seed
        self._reg: Ridge | None = None
        self._proj: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "SupervisedProjectionEncoder":
        assert y is not None
        rng = np.random.RandomState(self.seed)
        classes = sorted(set(y.tolist()))
        n_cls = max(2, len(classes))
        # Target coordinates on R^d per class
        targets_per_cls = rng.randn(n_cls, self.output_dimension)
        targets_per_cls /= np.linalg.norm(targets_per_cls, axis=1, keepdims=True) + 1e-12
        Y_target = targets_per_cls[y]
        self._reg = Ridge(alpha=1e-2).fit(X, Y_target)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self._reg is not None
        emb = self._reg.predict(X).astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return np.ascontiguousarray(emb / norms, dtype=np.float32)

    def save(self, path: Path) -> None:
        assert self._reg is not None
        np.savez(path, coef=self._reg.coef_, intercept=self._reg.intercept_)

    def metadata(self) -> dict[str, Any]:
        return {
            "encoder_type": "supervised_projection",
            "seed": self.seed,
            "resolved_device": "cpu",
            "final_loss": 0.0,
            "supervised": True,
        }


# ---------------------------------------------------------------------------
# 1. Parsing & loaders
# ---------------------------------------------------------------------------

def test_parse_state_edf_filename_supports_alphanumeric_ids() -> None:
    assert icv.parse_state_edf_filename("fullband250_dyad01_100_speak.edf") == ("1", "100", "speak")
    assert icv.parse_state_edf_filename("cut_dyad39_101_listen.edf") == ("39", "101", "listen")
    assert icv.parse_state_edf_filename("dyad_20_60_rest.edf") == ("20", "60", "rest")
    # Dyad 18 alphanumeric participant IDs documented in RESULTS_STATUS.md
    assert icv.parse_state_edf_filename("fullband250_dyad18_59a_speak.edf") == ("18", "59a", "speak")
    assert icv.parse_state_edf_filename("minusAlpha_dyad18_59b_listen.edf") == ("18", "59b", "listen")
    assert icv.parse_state_edf_filename("unrelated_notes.edf") is None
    assert icv.parse_state_edf_filename("fullband250_dyad18_59a_invalid.edf") is None


def test_load_dyad_manifest_aq_magnitude_and_delta6(tmp_path: Path) -> None:
    data_dir, manifest = write_synthetic_dyad_manifest_dataset(
        tmp_path / "manifest_ds",
        n_dyads=6,
        n_channels=12,
        n_times=120,
        include_flagged=True,
        include_daq7=True,
        include_alphanumeric_dyad18=True,
    )

    # Binary AQ magnitude (excludes flagged dyad 38, keeps dyad 18 and dyad 33)
    ds_mag = icv.load_dyad_manifest_dataset(
        data_dir, manifest, target="aq_magnitude", exclude_flagged=True
    )
    dyads_mag = sorted({s.dyad_id for s in ds_mag.segments}, key=icv.natural_sort_key)
    assert "18" in dyads_mag
    assert "38" not in dyads_mag
    assert "33" in dyads_mag
    assert ds_mag.class_names == ["Low", "High"]
    assert ds_mag.metadata["skipped_flagged"] == 2
    assert any(s.participant_id == "59a" for s in ds_mag.segments)

    # Six-class |dAQ| with drop_daq=(7,) drops dyad 33
    ds_d6 = icv.load_dyad_manifest_dataset(
        data_dir, manifest, target="aq_delta6", exclude_flagged=True, drop_daq=(7,)
    )
    dyads_d6 = sorted({s.dyad_id for s in ds_d6.segments}, key=icv.natural_sort_key)
    assert "33" not in dyads_d6
    assert "38" not in dyads_d6
    assert 7 not in ds_d6.metadata["kept_daq_values"]
    assert ds_d6.metadata["dropped_files"] == 2


@pytest.mark.skipif(not HAS_MNE_EDF, reason="mne + edfio/pyedflib not installed")
def test_load_state_edf_dataset_alphanumeric_and_sfreq_check(tmp_path: Path) -> None:
    edf_dir, gender_json = write_synthetic_state_edf_dataset(
        tmp_path / "state_edfs",
        n_dyads=3,
        n_channels=8,
        n_times=300,
        sfreq=250.0,
        include_alphanumeric_dyad18=True,
        include_faulty_dyad38=True,
        include_mixed_rate_file=False,
    )

    ds = icv.load_state_edf_dataset(
        edf_dir,
        group_by="dyad",
        gender_json=gender_json,
        sex="all",
        exclude_flagged=True,
    )
    pids = {s.participant_id for s in ds.segments}
    assert {"59a", "59b"} <= pids  # Dyad 18 preserved
    assert "98" not in pids  # Faulty (38, 98) excluded
    assert "99" in pids  # Unflagged partner of dyad 38 preserved
    assert "unrecognized_notes_file.edf" in ds.metadata["unmatched_edf_files"]
    assert ds.sfreq == 250.0
    assert ds.metadata["n_channels"] == 8  # VREF dropped

    # Sex-specific filtering works with alphanumeric IDs
    ds_f = icv.load_state_edf_dataset(
        edf_dir, group_by="dyad", gender_json=gender_json, sex="F", exclude_flagged=True
    )
    assert all(s.extra["gender"] == "F" for s in ds_f.segments)
    assert len(ds_f.segments) > 0

    # Mixed sampling rates MUST fail loudly when require_uniform_sfreq=True
    bad_dir, bad_gender = write_synthetic_state_edf_dataset(
        tmp_path / "mixed_rate_edfs",
        n_dyads=2,
        n_channels=6,
        n_times=300,
        sfreq=250.0,
        include_mixed_rate_file=True,
    )
    with pytest.raises(ValueError, match="Mixed sampling rates"):
        icv.load_state_edf_dataset(bad_dir, gender_json=bad_gender, require_uniform_sfreq=True)


def test_load_state_edf_dataset_with_mocked_mne(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify full EDF state loader logic even in environments without mne installed."""
    edf_dir = tmp_path / "mock_edfs"
    edf_dir.mkdir()

    file_specs: dict[str, tuple[float, int]] = {
        "fullband250_dyad18_59a_speak.edf": (250.0, 120),
        "fullband250_dyad18_59a_listen.edf": (250.0, 110),
        "fullband250_dyad18_59a_rest.edf": (250.0, 130),
        "fullband250_dyad18_59b_speak.edf": (250.0, 125),
        "fullband250_dyad18_59b_listen.edf": (250.0, 115),
        "fullband250_dyad18_59b_rest.edf": (250.0, 140),
        # Faulty (38, 98) should be excluded while partner (38, 99) is kept
        "fullband250_dyad38_98_speak.edf": (250.0, 120),
        "fullband250_dyad38_98_listen.edf": (250.0, 120),
        "fullband250_dyad38_98_rest.edf": (250.0, 120),
        "fullband250_dyad38_99_speak.edf": (250.0, 120),
        "fullband250_dyad38_99_listen.edf": (250.0, 120),
        "fullband250_dyad38_99_rest.edf": (250.0, 120),
        # Incomplete participant (missing rest) should be excluded
        "fullband250_dyad22_70_speak.edf": (250.0, 120),
        "fullband250_dyad22_70_listen.edf": (250.0, 120),
        # Unmatched stray EDF should be logged in metadata, never crash
        "notes_extra.edf": (250.0, 120),
    }
    for name in file_specs:
        (edf_dir / name).write_bytes(b"mock")

    gender_json = edf_dir / "gender.json"
    gender_json.write_text(
        json.dumps({"participant_gender": {"59a": "F", "59b": "M", "98": "F", "99": "F", "70": "M"}}),
        encoding="utf-8",
    )

    class FakeRaw:
        def __init__(self, sf: float, n_times: int) -> None:
            self.info = {"sfreq": sf}
            self.n_times = n_times
            self.ch_names = ["E1", "E2", "E3", "E4", "VREF", "STI 014"]

        def get_data(self) -> np.ndarray:
            return np.ones((len(self.ch_names), self.n_times), dtype=np.float64)

        def close(self) -> None:
            pass

    def fake_read_raw_edf(path: str, preload: bool = False, verbose: str = "ERROR") -> FakeRaw:
        sf, nt = file_specs[Path(path).name]
        return FakeRaw(sf, nt)

    fake_mne = types.ModuleType("mne")
    fake_mne.set_log_level = lambda lvl: None  # type: ignore[attr-defined]
    fake_mne.io = types.SimpleNamespace(read_raw_edf=fake_read_raw_edf)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mne", fake_mne)

    ds = icv.load_state_edf_dataset(
        edf_dir, group_by="dyad", gender_json=gender_json, sex="all", exclude_flagged=True
    )
    assert ds.crop_samples == 110  # global minimum across complete recordings
    assert ds.metadata["n_channels"] == 4  # VREF and STI 014 dropped
    assert {s.participant_id for s in ds.segments} == {"59a", "59b", "99"}
    assert ds.metadata["incomplete_participants_excluded"] == ["70"]
    assert ds.metadata["unmatched_edf_files"] == ["notes_extra.edf"]

    ds_female = icv.load_state_edf_dataset(
        edf_dir, group_by="participant", gender_json=gender_json, sex="F", exclude_flagged=True
    )
    assert {s.participant_id for s in ds_female.segments} == {"59a", "99"}
    assert ds_female.group_name == "participant"

    # Mixed sampling rates raise ValueError
    file_specs["fullband250_dyad18_59b_rest.edf"] = (1000.0, 140)
    with pytest.raises(ValueError, match="Mixed sampling rates"):
        icv.load_state_edf_dataset(edf_dir, gender_json=gender_json, require_uniform_sfreq=True)


# ---------------------------------------------------------------------------
# 2. Zero-leakage guarantees
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["logo", "group_kfold", "stratified_group_kfold"])
def test_build_cv_splits_strictly_disjoint_groups(tmp_path: Path, strategy: str) -> None:
    data_dir, manifest = write_synthetic_dyad_manifest_dataset(
        tmp_path / f"splits_{strategy}", n_dyads=6, n_channels=8, n_times=80, include_flagged=False
    )
    ds = icv.load_dyad_manifest_dataset(data_dir, manifest, target="aq_magnitude")
    splits = icv.build_cv_splits(ds.segments, strategy=strategy, n_splits=3, seed=0)

    expected_folds = 6 if strategy == "logo" else 3
    assert len(splits) == expected_folds

    all_test_indices: list[int] = []
    for tr, te in splits:
        tr_groups = {ds.segments[i].group_id for i in tr}
        te_groups = {ds.segments[i].group_id for i in te}
        assert tr_groups.isdisjoint(te_groups)
        assert set(tr).isdisjoint(set(te))
        all_test_indices.extend(te)
    assert sorted(all_test_indices) == list(range(len(ds.segments)))


def test_fold_local_channel_scaler_accuracy_and_immutability() -> None:
    rng = np.random.RandomState(0)
    a = rng.randn(50, 6).astype(np.float32) * 3.0 + 10.0
    b = rng.randn(70, 6).astype(np.float32) * 3.0 + 10.0
    # Make channel 2 constant to verify zero-std protection
    a[:, 2] = 5.0
    b[:, 2] = 5.0
    a_copy = a.copy()

    mean, std = icv.fit_channel_scaler([a, b])
    cat = np.concatenate([a, b], axis=0).astype(np.float64)
    np.testing.assert_allclose(mean, cat.mean(axis=0), atol=1e-5)
    expected_std = cat.std(axis=0)
    expected_std[expected_std == 0] = 1.0
    np.testing.assert_allclose(std, expected_std, atol=1e-5)
    assert std[2] == 1.0

    norm_a = icv.apply_channel_scaler(a, mean, std)
    assert norm_a.dtype == np.float32
    np.testing.assert_array_equal(a, a_copy)  # Input not mutated
    assert np.all(norm_a[:, 2] == 0.0)


def test_inductive_cv_zero_test_group_leakage_spy(tmp_path: Path) -> None:
    """Verify via a spy encoder that NO test-group data enters fit() or scaler stats."""
    n_channels = 6
    n_times = 60
    segments: list[icv.Segment] = []
    # Give group 'g_outlier' a huge +1000 offset on channel 0.
    # If normalization or encoder fit leaks test data, training mean would shift
    # and channel 0 of X_tr would contain values far from standard Gaussian,
    # whereas under strict fold-local scaling:
    #   - when g_outlier is held out, X_tr[:, 0] has mean ~0, std ~1 AND X_te[:, 0] is huge (>100)!
    for g_idx, gid in enumerate(["g0", "g1", "g2", "g_outlier"]):
        arr = generate_synthetic_eeg(n_times, n_channels, seed=100 + g_idx).T
        if gid == "g_outlier":
            arr[:, 0] += 1000.0
        segments.append(
            icv.Segment(
                segment_id=f"seg_{gid}",
                dyad_id=gid,
                group_id=gid,
                label=g_idx % 2,
                label_name="High" if g_idx % 2 else "Low",
                data=arr,
            )
        )

    ds = icv.DatasetSpec(
        segments=segments,
        class_names=["Low", "High"],
        task_name="leakage_spy",
        group_name="dyad",
    )

    observed_folds: list[dict[str, float]] = []

    class SpyEncoder(icv.SphericalPCAEncoder):
        def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "SpyEncoder":
            # Training input MUST be z-scored to mean ~0, std ~1 on train fold alone.
            np.testing.assert_allclose(X.mean(axis=0), 0.0, atol=1e-4)
            np.testing.assert_allclose(X.std(axis=0), 1.0, atol=1e-4)
            self._fit_max_abs = float(np.max(np.abs(X[:, 0])))
            return super().fit(X, y)

        def transform(self, X: np.ndarray) -> np.ndarray:
            observed_folds.append(
                {
                    "n": float(len(X)),
                    "ch0_mean": float(X[:, 0].mean()),
                    "fit_max_abs": float(self._fit_max_abs),
                }
            )
            return super().transform(X)

    icv.run_inductive_cv(
        dataset=ds,
        encoder_factory=lambda s: SpyEncoder(output_dimension=3, seed=s),
        out_dir=tmp_path / "spy_out",
        cv_strategy="logo",
        seeds=[0],
        decoders=["knn5"],
        verbose=False,
    )

    # In the fold where g_outlier is held out (sorted last), fit() never saw +1000
    # (fit_max_abs < 20) while transform(X_te) received the +1000 shifted signal (> 100).
    outlier_test_calls = [obs for obs in observed_folds if obs["ch0_mean"] > 100.0]
    assert len(outlier_test_calls) == 1
    assert outlier_test_calls[0]["fit_max_abs"] < 20.0


# ---------------------------------------------------------------------------
# 3. Controlled scientific benchmark: transductive leakage vs inductive truth
# ---------------------------------------------------------------------------

def test_transductive_leakage_vs_inductive_generalization(tmp_path: Path) -> None:
    """Demonstrate scientifically why inductive CV is required:

    1) Pure dyad-identity confound (random dyad labels, strong orthogonal dyad
       fingerprints): transductive supervised encoding leaks dyad identity and
       inflates accuracy, while inductive LODO remains near chance (~0.50).
    2) Shared cross-dyad class signal: inductive LODO generalizes well above chance.
    """
    # Regime A: Pure dyad-identity confound
    conf_dir, conf_man = write_synthetic_dyad_manifest_dataset(
        tmp_path / "confound",
        n_dyads=10,
        n_channels=16,
        n_times=150,
        regime="identity_confound",
        include_flagged=False,
        seed=11,
    )
    ds_conf = icv.load_dyad_manifest_dataset(conf_dir, conf_man, target="aq_magnitude")
    res_conf = icv.run_inductive_cv(
        dataset=ds_conf,
        encoder_factory=lambda s: SupervisedProjectionEncoder(output_dimension=3, seed=s),
        out_dir=tmp_path / "out_confound",
        cv_strategy="logo",
        seeds=[0],
        decoders=["knn5", "logreg"],
        max_train_eval_samples=2000,
        max_test_eval_samples=500,
        compare_transductive=True,
        verbose=False,
    )
    ind_conf_acc = res_conf["aggregate_across_seeds"]["knn5"]["balanced_accuracy_mean"]
    tr_conf_acc = res_conf["transductive_comparison"]["decoders"]["knn5"]["pooled_oof"]["balanced_accuracy"]
    delta = res_conf["transductive_comparison"]["transductive_minus_inductive"]["knn5"]["balanced_accuracy_delta"]

    # Transductive supervised encoder memorizes the confound -> high accuracy;
    # inductive LODO does NOT generalize to unseen dyads -> large positive leakage delta.
    assert tr_conf_acc > 0.85
    assert ind_conf_acc < 0.65
    assert delta > 0.25

    # Regime B: True shared cross-dyad signal
    sig_dir, sig_man = write_synthetic_dyad_manifest_dataset(
        tmp_path / "shared",
        n_dyads=8,
        n_channels=16,
        n_times=150,
        regime="shared_signal",
        include_flagged=False,
        seed=22,
    )
    ds_sig = icv.load_dyad_manifest_dataset(sig_dir, sig_man, target="aq_magnitude")
    res_sig = icv.run_inductive_cv(
        dataset=ds_sig,
        encoder_factory=lambda s: SupervisedProjectionEncoder(output_dimension=3, seed=s),
        out_dir=tmp_path / "out_shared",
        cv_strategy="logo",
        seeds=[0],
        decoders=["knn5", "logreg"],
        max_train_eval_samples=2000,
        max_test_eval_samples=500,
        verbose=False,
    )
    assert res_sig["aggregate_across_seeds"]["knn5"]["balanced_accuracy_mean"] > 0.90
    assert res_sig["aggregate_across_seeds"]["logreg"]["group_vote_accuracy_mean"] > 0.85


# ---------------------------------------------------------------------------
# 4. Multi-seed consistency, pairwise states, and idempotent checkpoint resume
# ---------------------------------------------------------------------------

def test_multiseed_consistency_pairwise_and_checkpoint_resume(tmp_path: Path) -> None:
    # Build an in-memory 3-state (speak/listen/rest) dataset across 4 dyads
    rng = np.random.RandomState(5)
    n_channels, n_times = 10, 120
    state_axes = rng.randn(3, n_channels)
    state_axes /= np.linalg.norm(state_axes, axis=1, keepdims=True) + 1e-12
    states = ["speak", "listen", "rest"]

    segments: list[icv.Segment] = []
    for d in range(4):
        for p in range(2):
            pid = f"{d}_{p}"
            for st_idx, st_name in enumerate(states):
                arr = generate_synthetic_eeg(
                    n_times,
                    n_channels,
                    seed=d * 100 + p * 10 + st_idx,
                    class_vector=state_axes[st_idx] * 2.5,
                ).T
                segments.append(
                    icv.Segment(
                        segment_id=f"dyad{d}_{pid}_{st_name}",
                        dyad_id=str(d),
                        participant_id=pid,
                        group_id=str(d),
                        label=st_idx,
                        label_name=st_name,
                        data=arr,
                    )
                )

    ds = icv.DatasetSpec(
        segments=segments,
        class_names=states,
        task_name="synthetic_states",
        group_name="dyad",
    )

    out_dir = tmp_path / "resume_out"
    fit_calls = {"count": 0}

    class CountingPCA(icv.SphericalPCAEncoder):
        def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "CountingPCA":
            fit_calls["count"] += 1
            return super().fit(X, y)

    summary1 = icv.run_inductive_cv(
        dataset=ds,
        encoder_factory=lambda s: CountingPCA(output_dimension=3, seed=s),
        out_dir=out_dir,
        cv_strategy="logo",
        seeds=[0, 1],
        decoders=["knn5", "knn5_cosine", "logreg"],
        max_train_eval_samples=1500,
        max_test_eval_samples=300,
        verbose=False,
    )
    assert fit_calls["count"] == 8  # 4 folds x 2 seeds

    # Multi-seed out-of-sample consistency computed cleanly
    cons = summary1["out_of_sample_embedding_consistency"]
    assert cons["n_seeds"] == 2
    assert cons["mean_r2"] is not None
    assert cons["mean_r2"] > 0.95  # PCA is deterministic up to sign -> R^2 ~ 1.0

    # Pairwise 3-state metrics present
    pw = summary1["by_seed"]["0"]["pairwise_knn5_oof"]
    assert set(pw.keys()) == {"speak_vs_listen", "speak_vs_rest", "listen_vs_rest"}
    for pm in pw.values():
        assert pm["balanced_accuracy"] > 0.80

    # Recording vote works; group vote skips mixed-label dyads cleanly
    rec_vote = summary1["by_seed"]["0"]["decoders"]["knn5"]["recording_majority_vote"]
    grp_vote = summary1["by_seed"]["0"]["decoders"]["knn5"]["group_majority_vote"]
    assert rec_vote["n_units"] == len(segments)
    assert rec_vote["accuracy"] > 0.85
    assert grp_vote["n_units"] == 0
    assert grp_vote["skipped_mixed_label_units"] == 4

    # Simulate interruption: delete ONE fold checkpoint and resume
    (out_dir / "seed1" / "fold002" / "fold_metrics.json").unlink()
    fit_calls["count"] = 0
    summary2 = icv.run_inductive_cv(
        dataset=ds,
        encoder_factory=lambda s: CountingPCA(output_dimension=3, seed=s),
        out_dir=out_dir,
        cv_strategy="logo",
        seeds=[0, 1],
        decoders=["knn5", "knn5_cosine", "logreg"],
        max_train_eval_samples=1500,
        max_test_eval_samples=300,
        verbose=False,
    )
    assert fit_calls["count"] == 1  # ONLY the missing fold was recomputed!
    assert summary2["aggregate_across_seeds"] == summary1["aggregate_across_seeds"]


# ---------------------------------------------------------------------------
# 5. CEBRAEncoder adapter test (mocked cebra + torch)
# ---------------------------------------------------------------------------

def test_cebra_encoder_adapter_forwards_config_and_records_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorded: dict[str, Any] = {}

    class DummyCEBRA:
        def __init__(self, **kwargs: Any) -> None:
            recorded["init_kwargs"] = kwargs
            self.device_ = "cpu"
            self.state_dict_ = {"loss": [2.5, 1.8, 1.25]}

        def fit(self, X: np.ndarray, *args: Any) -> "DummyCEBRA":
            recorded["fit_args_len"] = 1 + len(args)
            recorded["fit_shape"] = X.shape
            return self

        def transform(self, X: np.ndarray) -> np.ndarray:
            return np.ones((len(X), recorded["init_kwargs"]["output_dimension"]), dtype=np.float32)

        def save(self, path: str) -> None:
            Path(path).write_bytes(b"dummy_pt")

    fake_cebra = types.ModuleType("cebra")
    fake_cebra.__version__ = "0.6.0-mock"  # type: ignore[attr-defined]
    fake_cebra.CEBRA = DummyCEBRA  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cebra", fake_cebra)

    if importlib.util.find_spec("torch") is None:
        fake_torch = types.ModuleType("torch")
        fake_torch.__version__ = "2.0.0-mock"  # type: ignore[attr-defined]
        fake_torch.manual_seed = lambda s: None  # type: ignore[attr-defined]
        fake_cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda s: None)
        fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

    X = np.random.randn(40, 8).astype(np.float32)
    y = np.array([0, 1] * 20, dtype=np.int64)

    # Supervised time_delta mode
    enc = icv.CEBRAEncoder(seed=3, cebra_kwargs={"max_iterations": 100})
    enc.fit(X, y)
    emb = enc.transform(X)
    assert emb.shape == (40, 3)
    assert recorded["fit_args_len"] == 2
    assert recorded["init_kwargs"]["model_architecture"] == "offset10-model"
    assert recorded["init_kwargs"]["temperature"] == 1.12
    assert recorded["init_kwargs"]["max_iterations"] == 100

    meta = enc.metadata()
    assert meta["final_loss"] == 1.25
    assert meta["resolved_device"] == "cpu"
    assert meta["cebra_version"] == "0.6.0-mock"
    assert meta["supervised"] is True

    ckpt = tmp_path / "model.pt"
    enc.save(ckpt)
    assert ckpt.exists()

    # Unsupervised CEBRA-Time mode omits labels on fit()
    enc_u = icv.CEBRAEncoder(seed=3, cebra_kwargs={"conditional": "time", "max_iterations": 50})
    enc_u.fit(X, y)
    assert recorded["fit_args_len"] == 1
    assert enc_u.metadata()["supervised"] is False


# ---------------------------------------------------------------------------
# 6. End-to-end CLI subprocess tests
# ---------------------------------------------------------------------------

def test_cli_help_dry_run_and_end_to_end_execution(tmp_path: Path) -> None:
    cli_script = CEBRA_TRAINING_DIR / "run_inductive_cv.py"

    # --help
    r_help = subprocess.run(
        [sys.executable, str(cli_script), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_help.returncode == 0
    assert "--cv-strategy" in r_help.stdout
    assert "--compare-transductive" in r_help.stdout

    # Synthetic manifest dataset
    data_dir, manifest = write_synthetic_dyad_manifest_dataset(
        tmp_path / "cli_ds",
        n_dyads=6,
        n_channels=10,
        n_times=100,
        regime="shared_signal",
        include_flagged=True,
    )
    out_dir = tmp_path / "cli_out"

    # --dry-run
    r_dry = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--mode",
            "dyad-manifest",
            "--data-dir",
            str(data_dir),
            "--manifest",
            str(manifest),
            "--out-dir",
            str(out_dir),
            "--cv-strategy",
            "stratified_group_kfold",
            "--n-splits",
            "3",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_dry.returncode == 0, r_dry.stderr
    assert "DRY RUN" in r_dry.stdout
    assert not (out_dir / "summary.json").exists()

    # Full run with linear PCA baseline + transductive comparison + plots
    r_run = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--mode",
            "dyad-manifest",
            "--data-dir",
            str(data_dir),
            "--manifest",
            str(manifest),
            "--out-dir",
            str(out_dir),
            "--encoder",
            "pca",
            "--cv-strategy",
            "stratified_group_kfold",
            "--n-splits",
            "3",
            "--seeds",
            "0",
            "1",
            "--decoders",
            "knn5",
            "logreg",
            "--max-train-eval-samples",
            "800",
            "--max-test-eval-samples",
            "400",
            "--compare-transductive",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_run.returncode == 0, r_run.stderr
    assert "INDUCTIVE_CV_DONE" in r_run.stdout

    for expected in (
        "provenance.json",
        "summary.json",
        "fold_metrics.csv",
        "inductive_cv_summary.md",
        "inductive_confusion_knn5.png",
        "inductive_vs_transductive.png",
    ):
        assert (out_dir / expected).exists(), f"Missing output artifact: {expected}"

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["aggregate_across_seeds"]["knn5"]["balanced_accuracy_mean"] > 0.85
    assert summary["out_of_sample_embedding_consistency"]["mean_r2"] is not None
    assert summary["transductive_comparison"] is not None


def test_cli_aq_delta6_multiclass_and_svm_decoders(tmp_path: Path) -> None:
    """Verify six-class |dAQ| target with --drop-daq 7 and SVM decoders end-to-end."""
    cli_script = CEBRA_TRAINING_DIR / "run_inductive_cv.py"
    data_dir, manifest = write_synthetic_dyad_manifest_dataset(
        tmp_path / "delta6_ds",
        n_dyads=12,
        n_channels=10,
        n_times=80,
        regime="shared_signal",
        include_flagged=True,
        include_daq7=True,
        seed=99,
    )
    out_dir = tmp_path / "delta6_out"
    res = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "--mode",
            "dyad-manifest",
            "--data-dir",
            str(data_dir),
            "--manifest",
            str(manifest),
            "--target",
            "aq_delta6",
            "--drop-daq",
            "7",
            "--encoder",
            "pca",
            "--cv-strategy",
            "group_kfold",
            "--n-splits",
            "3",
            "--decoders",
            "knn5",
            "svm_linear",
            "svm_rbf",
            "--max-train-eval-samples",
            "600",
            "--max-test-eval-samples",
            "300",
            "--out-dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["task_name"] == "dyad_aq_delta6"
    assert "|dAQ|=7" not in summary["class_names"]
    assert set(summary["aggregate_across_seeds"].keys()) == {"knn5", "svm_linear", "svm_rbf"}
    assert len(summary["by_seed"]["0"]["pairwise_knn5_oof"]) > 0
    assert (out_dir / "inductive_confusion_knn5.png").exists()
