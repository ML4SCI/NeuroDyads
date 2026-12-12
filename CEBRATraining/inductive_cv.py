"""
CEBRATraining/inductive_cv.py
=============================
Core engine for strictly inductive (leakage-free) grouped cross-validation on
NeuroDyads EEG datasets.

Why this module exists
----------------------
As documented in ``RESULTS_STATUS.md`` (Limitations), the existing training
scripts perform *transductive* evaluation: channel z-scoring is computed across
all recordings, a single CEBRA encoder is trained on every dyad/participant
(including the group later held out by the decoder), runs use a single fixed
initialization seed (0), and several scripts omit balanced accuracy / macro-F1
or resolved compute-device provenance.

This module implements strict *inductive* grouped cross-validation:

1. **Group-disjoint outer folds** (Leave-One-Group-Out / LODO / LOPO,
   ``GroupKFold``, or ``StratifiedGroupKFold``) over dyad or participant IDs.
2. **Fold-local channel normalization** (float64-accumulated mean/std fitted
   strictly on training-fold segments and applied to held-out test segments).
3. **Inductive encoder training**: a fresh encoder (CEBRA by default, or
   optional spherical PCA linear baseline) is trained *only* on training-fold
   segments, then transforms the unseen held-out test segments out of sample.
4. **Multi-decoder evaluation** (5-NN Euclidean, 5-NN cosine, logistic
   regression, linear SVM, RBF SVM) with fold-local embedding scaling, pooled
   out-of-fold metrics (accuracy, balanced accuracy, macro-F1, per-class
   recall, confusion matrix), recording/group majority-vote aggregation, and
   optional pairwise binary decoding (e.g. speak vs listen / rest).
5. **Multi-seed stability & provenance**: aggregates metrics across multiple
   initialization seeds, quantifies out-of-sample embedding consistency across
   seeds via linear alignment R^2, and records resolved compute device plus
   software versions.
6. **Checkpointing & resume**: each ``(seed, fold)`` persists predictions and
   metadata so interrupted runs resume idempotently.
"""
from __future__ import annotations

import collections
import csv
import datetime as _dt
import json
import platform
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Default CEBRA configuration matching CEBRA_250Hz_Pipeline.md Section 7.
DEFAULT_CEBRA_CONFIG: dict[str, Any] = {
    "model_architecture": "offset10-model",
    "batch_size": 512,
    "learning_rate": 3e-4,
    "temperature": 1.12,
    "conditional": "time_delta",
    "output_dimension": 3,
    "distance": "cosine",
    "time_offsets": 10,
    "max_iterations": 5000,
    "device": "cuda_if_available",
    "verbose": True,
}

# Known artifact-flagged (dyad_id, participant_id) pairs (alphanumeric-safe).
DEFAULT_FAULTY_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {("38", "98"), ("41", "104")}
)

# Alphanumeric-safe filename regex supporting integer IDs (e.g. 100) and
# suffixed IDs like Dyad 18's 59a / 59b documented in RESULTS_STATUS.md.
STATE_EDF_RE = re.compile(
    r"^(?:[A-Za-z0-9_-]+_)?dyad_?(?P<dyad>\d+)_(?P<pid>[A-Za-z0-9]+)_"
    r"(?P<role>speak|listen|rest)\.edf$",
    re.IGNORECASE,
)

NON_EEG_TOKENS = ("VREF", "STATUS", "TRIGGER", "STI", "ANNOT")

SUPPORTED_DECODERS = ("knn5", "knn5_cosine", "logreg", "svm_linear", "svm_rbf")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    """One continuous recording segment belonging to a single group."""

    segment_id: str
    dyad_id: str
    group_id: str
    label: int
    label_name: str
    participant_id: str | None = None
    path: Path | None = None
    data: np.ndarray | None = None  # shape (T, C), float32
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetSpec:
    """Container describing an ordered list of EEG segments and label schema."""

    segments: list[Segment]
    class_names: list[str]
    task_name: str
    group_name: str
    sfreq: float | None = None
    crop_samples: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# General helpers & provenance
# ---------------------------------------------------------------------------

def natural_sort_key(text: str) -> tuple[Any, ...]:
    """Natural sort key so '2' < '10' and '59a' < '59b' < '60'."""
    parts = re.split(r"(\d+)", str(text))
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def normalize_id(raw_value: Any) -> str:
    """Normalize integer or alphanumeric IDs consistently (e.g. 18.0 -> '18', '59a' -> '59a')."""
    if isinstance(raw_value, (int, np.integer)):
        return str(int(raw_value))
    if isinstance(raw_value, (float, np.floating)):
        if np.isfinite(raw_value) and float(raw_value).is_integer():
            return str(int(raw_value))
        return str(raw_value).strip()
    text = str(raw_value).strip()
    if re.fullmatch(r"\d+\.0+", text):
        return str(int(float(text)))
    if re.fullmatch(r"0+\d+", text):
        return str(int(text))
    return text


def to_time_by_channels(arr: np.ndarray) -> np.ndarray:
    """Ensure a 2D EEG array has shape ``(n_times, n_channels)``."""
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D EEG array, got shape {arr.shape}")
    if arr.shape[0] < arr.shape[1]:
        return arr.T
    return arr


def eeg_channel_indices(ch_names: Sequence[str]) -> list[int]:
    """Return channel indices excluding reference/trigger/annotation channels."""
    return [
        i
        for i, name in enumerate(ch_names)
        if not any(tok in name.upper() for tok in NON_EEG_TOKENS)
    ]


def parse_state_edf_filename(filename: str) -> tuple[str, str, str] | None:
    """Parse ``(dyad_id, participant_id, role)`` from an EDF filename.

    Supports integer and alphanumeric participant IDs (e.g. ``59a``, ``59b``).
    Returns ``None`` if the filename does not match.
    """
    m = STATE_EDF_RE.match(Path(filename).name)
    if not m:
        return None
    dyad = normalize_id(m.group("dyad"))
    pid = normalize_id(m.group("pid"))
    role = m.group("role").lower()
    return dyad, pid, role


def collect_environment_provenance(requested_device: str = "auto") -> dict[str, Any]:
    """Collect software and compute-device metadata for reproducibility."""
    info: dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "requested_device": requested_device,
    }
    try:
        import sklearn

        info["sklearn_version"] = sklearn.__version__
    except Exception:
        info["sklearn_version"] = None

    try:
        import torch

        info["torch_version"] = torch.__version__
        cuda_avail = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_avail
        if cuda_avail:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = getattr(torch.version, "cuda", None)
        else:
            info["gpu_name"] = None
            info["cuda_version"] = None
    except Exception:
        info["torch_version"] = None
        info["cuda_available"] = False
        info["gpu_name"] = None
        info["cuda_version"] = None

    try:
        import cebra

        info["cebra_version"] = getattr(cebra, "__version__", "unknown")
    except Exception:
        info["cebra_version"] = None

    return info


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_dyad_manifest_dataset(
    data_dir: str | Path,
    manifest_path: str | Path,
    target: str = "aq_magnitude",
    exclude_flagged: bool = True,
    drop_daq: Sequence[int] = (7,),
    max_samples_per_file: int | None = None,
    preload: bool = True,
) -> DatasetSpec:
    """Load speaker-first dyad ``.npy`` files described by a manifest CSV.

    Compatible with ``fullband250_manifest.csv`` produced by
    ``CEBRAInputs/batch_speaker_first_stack.py``.
    """
    if target not in ("aq_magnitude", "aq_delta6"):
        raise ValueError(f"Unsupported manifest target {target!r}; expected 'aq_magnitude' or 'aq_delta6'")

    data_root = Path(data_dir)
    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_file}")

    raw_rows: list[dict[str, Any]] = []
    skipped_flagged = 0
    skipped_missing = 0
    with open(manifest_file, "r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if exclude_flagged and str(row.get("flagged", "")).strip().lower() == "true":
                skipped_flagged += 1
                continue
            npy_name = row["output_npy"].strip()
            npy_path = data_root / npy_name
            if not npy_path.exists():
                skipped_missing += 1
                continue
            dyad_id = normalize_id(row["dyad_id"])
            entry: dict[str, Any] = {
                "npy": npy_name,
                "path": npy_path,
                "dyad_id": dyad_id,
                "speaker_id": normalize_id(row["speaker_id"]) if row.get("speaker_id") else None,
                "listener_id": normalize_id(row["listener_id"]) if row.get("listener_id") else None,
                "sfreq": float(row["sfreq"]) if row.get("sfreq") not in (None, "") else None,
                "aq_magnitude": int(float(row["aq_magnitude"])) if row.get("aq_magnitude") not in (None, "") else None,
                "abs_daq": int(round(float(row["abs_daq"]))) if row.get("abs_daq") not in (None, "") else None,
            }
            raw_rows.append(entry)

    raw_rows.sort(key=lambda r: (natural_sort_key(r["dyad_id"]), r["npy"]))
    if not raw_rows:
        raise ValueError(
            f"No usable .npy files found from manifest {manifest_file} in {data_root} "
            f"(skipped_flagged={skipped_flagged}, skipped_missing={skipped_missing})"
        )

    drop_set = {int(v) for v in drop_daq}
    dropped_rows = 0
    if target == "aq_magnitude":
        usable = [r for r in raw_rows if r["aq_magnitude"] is not None]
        class_names = ["Low", "High"]
        label_fn = lambda r: (int(r["aq_magnitude"]), class_names[int(r["aq_magnitude"])])
        extra_meta: dict[str, Any] = {}
    else:
        usable = []
        for r in raw_rows:
            if r["abs_daq"] is None:
                continue
            if r["abs_daq"] in drop_set:
                dropped_rows += 1
                continue
            usable.append(r)
        kept_vals = sorted({int(r["abs_daq"]) for r in usable})
        if len(kept_vals) < 2:
            raise ValueError(f"Need at least 2 distinct |dAQ| classes after dropping {sorted(drop_set)}; got {kept_vals}")
        daq_to_cls = {v: i for i, v in enumerate(kept_vals)}
        class_names = [f"|dAQ|={v}" for v in kept_vals]
        label_fn = lambda r: (daq_to_cls[int(r["abs_daq"])], f"|dAQ|={int(r['abs_daq'])}")
        extra_meta = {
            "kept_daq_values": kept_vals,
            "dropped_daq_values": sorted(drop_set),
            "dropped_files": dropped_rows,
            "label_map_daq_to_class": {str(k): v for k, v in daq_to_cls.items()},
        }

    segments: list[Segment] = []
    n_channels: int | None = None
    sfreqs: set[float] = set()
    for r in usable:
        cls_idx, cls_name = label_fn(r)
        arr: np.ndarray | None = None
        if preload:
            arr = to_time_by_channels(np.load(r["path"]).astype(np.float32))
            if max_samples_per_file is not None and arr.shape[0] > max_samples_per_file:
                arr = arr[:max_samples_per_file]
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            if n_channels is None:
                n_channels = int(arr.shape[1])
            elif arr.shape[1] != n_channels:
                raise ValueError(
                    f"Channel count mismatch in {r['npy']}: got {arr.shape[1]}, expected {n_channels}"
                )
        if r["sfreq"] is not None:
            sfreqs.add(round(float(r["sfreq"]), 4))
        segments.append(
            Segment(
                segment_id=r["npy"],
                dyad_id=r["dyad_id"],
                participant_id=r["speaker_id"],
                group_id=r["dyad_id"],
                label=cls_idx,
                label_name=cls_name,
                path=r["path"],
                data=arr,
                extra={
                    "speaker_id": r["speaker_id"],
                    "listener_id": r["listener_id"],
                    "abs_daq": r["abs_daq"],
                    "aq_magnitude": r["aq_magnitude"],
                },
            )
        )

    sfreq = next(iter(sfreqs)) if len(sfreqs) == 1 else None
    return DatasetSpec(
        segments=segments,
        class_names=class_names,
        task_name=f"dyad_{target}",
        group_name="dyad",
        sfreq=sfreq,
        crop_samples=max_samples_per_file,
        metadata={
            "source_manifest": str(manifest_file),
            "data_dir": str(data_root),
            "skipped_flagged": skipped_flagged,
            "skipped_missing": skipped_missing,
            "n_channels": n_channels,
            "sfreqs_seen": sorted(sfreqs),
            **extra_meta,
        },
    )


def load_state_edf_dataset(
    input_dir: str | Path,
    states: Sequence[str] = ("speak", "listen", "rest"),
    group_by: str = "dyad",
    gender_json: str | Path | None = None,
    sex: str = "all",
    exclude_flagged: bool = True,
    faulty_pairs: frozenset[tuple[str, str]] = DEFAULT_FAULTY_PAIRS,
    max_samples_per_file: int | None = None,
    require_uniform_sfreq: bool = True,
) -> DatasetSpec:
    """Load participant-level speaking/listening/resting EDFs.

    Supports alphanumeric participant IDs (e.g. ``59a``, ``59b``), verifies
    one recording per ``(participant, state)``, validates uniform sampling rate,
    and explicitly reports any unmatched EDF filenames.
    """
    if group_by not in ("dyad", "participant"):
        raise ValueError(f"group_by must be 'dyad' or 'participant', got {group_by!r}")
    if sex not in ("all", "M", "F"):
        raise ValueError(f"sex must be 'all', 'M', or 'F', got {sex!r}")
    if sex != "all" and gender_json is None:
        raise ValueError("--gender-json is required when filtering by --sex M/F")

    try:
        import mne
    except ImportError as exc:
        raise ImportError(
            "mne is required to load EDF files (pip install 'mne>=1.0')."
        ) from exc

    mne.set_log_level("ERROR")
    target_states = tuple(s.lower() for s in states)
    state_to_idx = {s: i for i, s in enumerate(target_states)}

    participant_gender: dict[str, str] | None = None
    if gender_json is not None:
        with open(gender_json, "r", encoding="utf-8") as fh:
            raw_pg = json.load(fh).get("participant_gender", {})
        participant_gender = {normalize_id(k): str(v).strip().upper() for k, v in raw_pg.items()}

    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"EDF input directory not found: {root}")

    candidates: list[dict[str, Any]] = []
    unmatched_files: list[str] = []
    excluded_flagged_files: list[str] = []

    for edf_path in sorted(root.glob("*.edf")):
        parsed = parse_state_edf_filename(edf_path.name)
        if parsed is None:
            unmatched_files.append(edf_path.name)
            continue
        dyad_id, pid, role = parsed
        if role not in state_to_idx:
            continue
        if exclude_flagged and (dyad_id, pid) in faulty_pairs:
            excluded_flagged_files.append(edf_path.name)
            continue
        if participant_gender is not None:
            if pid not in participant_gender:
                continue
            if sex != "all" and participant_gender[pid] != sex:
                continue
        candidates.append(
            {
                "path": edf_path,
                "dyad_id": dyad_id,
                "participant_id": pid,
                "role": role,
                "gender": participant_gender.get(pid) if participant_gender is not None else None,
            }
        )

    if not candidates:
        raise ValueError(
            f"No matching EDF files found in {root} "
            f"(unmatched={len(unmatched_files)}, excluded_flagged={len(excluded_flagged_files)})"
        )

    # Keep only participants who have every requested state.
    have_states: dict[str, set[str]] = collections.defaultdict(set)
    for item in candidates:
        have_states[item["participant_id"]].add(item["role"])
    complete_pids = {p for p, st in have_states.items() if set(target_states) <= st}
    incomplete_pids = sorted(set(have_states) - complete_pids, key=natural_sort_key)
    usable = [c for c in candidates if c["participant_id"] in complete_pids]

    # Precondition: exactly one recording per (participant_id, state).
    counts = collections.Counter((c["participant_id"], c["role"]) for c in usable)
    dupes = {f"{p}:{r}": cnt for (p, r), cnt in counts.items() if cnt != 1}
    if dupes:
        raise ValueError(
            f"Duplicate recordings detected for (participant, state) pairs: {dupes}"
        )

    usable.sort(
        key=lambda c: (
            natural_sort_key(c["dyad_id"]),
            natural_sort_key(c["participant_id"]),
            state_to_idx[c["role"]],
        )
    )

    sfreqs: list[float] = []
    n_times_list: list[int] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in usable:
            raw_hdr = mne.io.read_raw_edf(str(c["path"]), preload=False, verbose="ERROR")
            sfreqs.append(float(raw_hdr.info["sfreq"]))
            n_times_list.append(int(raw_hdr.n_times))
            raw_hdr.close()

    unique_sfreqs = sorted({round(sf, 4) for sf in sfreqs})
    if require_uniform_sfreq and len(unique_sfreqs) > 1:
        raise ValueError(
            f"Mixed sampling rates detected across EDFs: {unique_sfreqs} Hz. "
            "Resample all recordings to a uniform rate (e.g. 250 Hz) before training."
        )

    crop = min(n_times_list)
    if max_samples_per_file is not None:
        crop = min(crop, int(max_samples_per_file))

    segments: list[Segment] = []
    n_channels: int | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in usable:
            raw = mne.io.read_raw_edf(str(c["path"]), preload=True, verbose="ERROR")
            picks = eeg_channel_indices(raw.ch_names)
            arr = raw.get_data()[picks][:, :crop].T.astype(np.float32)
            raw.close()
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            if n_channels is None:
                n_channels = int(arr.shape[1])
            elif arr.shape[1] != n_channels:
                raise ValueError(
                    f"Channel count mismatch in {c['path'].name}: got {arr.shape[1]}, expected {n_channels}"
                )
            grp = c["dyad_id"] if group_by == "dyad" else c["participant_id"]
            segments.append(
                Segment(
                    segment_id=c["path"].name,
                    dyad_id=c["dyad_id"],
                    participant_id=c["participant_id"],
                    group_id=grp,
                    label=state_to_idx[c["role"]],
                    label_name=c["role"],
                    path=c["path"],
                    data=arr,
                    extra={"role": c["role"], "gender": c["gender"]},
                )
            )

    return DatasetSpec(
        segments=segments,
        class_names=list(target_states),
        task_name=f"participant_states_{sex}",
        group_name=group_by,
        sfreq=unique_sfreqs[0] if len(unique_sfreqs) == 1 else None,
        crop_samples=int(crop),
        metadata={
            "input_dir": str(root),
            "sex_filter": sex,
            "n_participants": len(complete_pids),
            "incomplete_participants_excluded": incomplete_pids,
            "unmatched_edf_files": unmatched_files,
            "excluded_flagged_files": excluded_flagged_files,
            "sfreqs_seen": unique_sfreqs,
            "n_channels": n_channels,
        },
    )


# ---------------------------------------------------------------------------
# Leakage-free splitting & fold-local normalization
# ---------------------------------------------------------------------------

def build_cv_splits(
    segments: Sequence[Segment],
    strategy: str = "logo",
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[list[int], list[int]]]:
    """Generate strictly group-disjoint ``(train_seg_indices, test_seg_indices)`` folds.

    Every segment sharing a ``group_id`` is guaranteed to stay together on the
    same side of each split.
    """
    if not segments:
        raise ValueError("Cannot build CV splits from an empty segment list.")

    groups = np.array([s.group_id for s in segments], dtype=object)
    labels = np.array([s.label for s in segments], dtype=np.int64)
    unique_groups = sorted(set(groups.tolist()), key=natural_sort_key)
    n_groups = len(unique_groups)
    if n_groups < 2:
        raise ValueError(f"Need at least 2 distinct groups for grouped CV, got {n_groups}.")

    splits: list[tuple[list[int], list[int]]] = []
    if strategy == "logo":
        for grp in unique_groups:
            te = [i for i, g in enumerate(groups) if g == grp]
            tr = [i for i, g in enumerate(groups) if g != grp]
            splits.append((tr, te))
    elif strategy == "group_kfold":
        eff_splits = min(int(n_splits), n_groups)
        if eff_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        splitter = GroupKFold(n_splits=eff_splits)
        dummy_x = np.zeros((len(segments), 1), dtype=np.float32)
        for tr_idx, te_idx in splitter.split(dummy_x, labels, groups):
            splits.append((tr_idx.tolist(), te_idx.tolist()))
    elif strategy == "stratified_group_kfold":
        eff_splits = min(int(n_splits), n_groups)
        if eff_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        # Verify at least 2 groups exist across the dataset and warn/fail clearly if impossible.
        splitter = StratifiedGroupKFold(
            n_splits=eff_splits, shuffle=True, random_state=int(seed)
        )
        dummy_x = np.zeros((len(segments), 1), dtype=np.float32)
        for tr_idx, te_idx in splitter.split(dummy_x, labels, groups):
            splits.append((tr_idx.tolist(), te_idx.tolist()))
    else:
        raise ValueError(
            f"Unknown CV strategy {strategy!r}; choose 'logo', 'group_kfold', or 'stratified_group_kfold'."
        )

    # Defensive verification: strict disjointness on indices AND groups.
    n_seg = len(segments)
    seen_test: list[int] = []
    for fold_idx, (tr, te) in enumerate(splits):
        tr_set, te_set = set(tr), set(te)
        if not tr_set.isdisjoint(te_set):
            raise AssertionError(f"Fold {fold_idx}: train/test segment indices overlap!")
        if len(tr_set) + len(te_set) != n_seg:
            raise AssertionError(f"Fold {fold_idx}: train/test indices do not partition all segments!")
        tr_groups = {segments[i].group_id for i in tr}
        te_groups = {segments[i].group_id for i in te}
        if not tr_groups.isdisjoint(te_groups):
            raise AssertionError(
                f"Fold {fold_idx}: group leakage detected: {tr_groups & te_groups}"
            )
        seen_test.extend(te)
    if sorted(seen_test) != list(range(n_seg)):
        raise AssertionError("CV folds do not partition all segments into exact out-of-fold sets.")
    return splits


def fit_channel_scaler(arrays: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel z-score ``(mean, std)`` strictly on training arrays using float64 two-pass stats."""
    if not arrays:
        raise ValueError("fit_channel_scaler received no arrays.")
    n_channels = int(arrays[0].shape[1])
    total_samples = 0
    sum_c = np.zeros(n_channels, dtype=np.float64)
    for arr in arrays:
        if arr.ndim != 2 or arr.shape[1] != n_channels:
            raise ValueError(f"Inconsistent array shape {arr.shape}; expected (*, {n_channels})")
        total_samples += int(arr.shape[0])
        sum_c += arr.sum(axis=0, dtype=np.float64)
    if total_samples == 0:
        raise ValueError("Training arrays contain zero samples.")
    mean = sum_c / float(total_samples)

    sq_diff = np.zeros(n_channels, dtype=np.float64)
    for arr in arrays:
        diff = arr.astype(np.float64, copy=False) - mean
        sq_diff += np.einsum("ij,ij->j", diff, diff)
    std = np.sqrt(sq_diff / float(total_samples))
    std[std == 0.0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def apply_channel_scaler(
    arr: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Apply a fitted channel z-score scaler without mutating ``arr``."""
    out = (arr.astype(np.float32, copy=True) - mean[None, :]) / std[None, :]
    return np.ascontiguousarray(out, dtype=np.float32)


def _concat_normalized(
    segments: Sequence[Segment],
    indices: Sequence[int],
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build contiguous normalized ``(X, y, segment_lengths)`` for a list of segment indices."""
    blocks: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    lengths: list[int] = []
    for idx in indices:
        seg = segments[idx]
        if seg.data is None:
            raise ValueError(f"Segment {seg.segment_id} has no loaded data array.")
        x_norm = apply_channel_scaler(seg.data, mean, std)
        n = int(x_norm.shape[0])
        blocks.append(x_norm)
        ys.append(np.full(n, int(seg.label), dtype=np.int64))
        lengths.append(n)
    X = np.ascontiguousarray(np.concatenate(blocks, axis=0), dtype=np.float32)
    y = np.concatenate(ys, axis=0)
    return X, y, lengths


# ---------------------------------------------------------------------------
# Pluggable embedding encoders (CEBRA + linear Spherical PCA baseline)
# ---------------------------------------------------------------------------

class EmbeddingEncoder(Protocol):
    """Minimal fit/transform interface for inductive neural embedding models."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "EmbeddingEncoder": ...
    def transform(self, X: np.ndarray) -> np.ndarray: ...
    def save(self, path: Path) -> None: ...
    def metadata(self) -> dict[str, Any]: ...


class CEBRAEncoder:
    """Wrapper around ``cebra.CEBRA`` with deterministic seeding and device logging."""

    def __init__(
        self,
        seed: int = 0,
        cebra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.seed = int(seed)
        self.config = dict(DEFAULT_CEBRA_CONFIG)
        if cebra_kwargs:
            self.config.update(cebra_kwargs)
        self._model: Any = None
        self._meta: dict[str, Any] = {
            "encoder_type": "cebra",
            "seed": self.seed,
            "config": dict(self.config),
        }

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "CEBRAEncoder":
        try:
            import torch
            import cebra
            from cebra import CEBRA
        except ImportError as exc:
            raise ImportError(
                "PyTorch and CEBRA are required for --encoder cebra "
                "(install per requirements-250hz.txt, or use --encoder pca for a linear baseline)."
            ) from exc

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        model = CEBRA(**self.config)
        conditional = str(self.config.get("conditional", "time_delta")).lower()
        if conditional == "time" or y is None:
            model.fit(X)
        else:
            model.fit(X, y)

        self._model = model
        loss_hist = list(getattr(model, "state_dict_", {}).get("loss", []))
        resolved_dev = str(getattr(model, "device_", self.config.get("device", "unknown")))
        self._meta.update(
            {
                "final_loss": float(loss_hist[-1]) if loss_hist else None,
                "n_loss_steps": len(loss_hist),
                "resolved_device": resolved_dev,
                "torch_version": torch.__version__,
                "cebra_version": getattr(cebra, "__version__", "unknown"),
                "supervised": conditional != "time" and y is not None,
            }
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("CEBRAEncoder must be fitted before transform().")
        return np.asarray(self._model.transform(X), dtype=np.float32)

    def save(self, path: Path) -> None:
        if self._model is None:
            raise RuntimeError("CEBRAEncoder must be fitted before save().")
        self._model.save(str(path))

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)


class SphericalPCAEncoder:
    """Fast, linear unsupervised embedding baseline (optional L2 unit-sphere projection).

    Useful both as a principled linear baseline against nonlinear CEBRA
    embeddings and for fast CPU/CI end-to-end validation without GPU hardware.
    """

    def __init__(
        self,
        output_dimension: int = 3,
        seed: int = 0,
        normalize_sphere: bool = True,
    ) -> None:
        self.output_dimension = int(output_dimension)
        self.seed = int(seed)
        self.normalize_sphere = bool(normalize_sphere)
        self._pca: PCA | None = None
        self._meta: dict[str, Any] = {
            "encoder_type": "spherical_pca" if normalize_sphere else "pca",
            "seed": self.seed,
            "output_dimension": self.output_dimension,
            "normalize_sphere": self.normalize_sphere,
            "resolved_device": "cpu",
            "supervised": False,
        }

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "SphericalPCAEncoder":
        n_comp = min(self.output_dimension, X.shape[0], X.shape[1])
        pca = PCA(n_components=n_comp, random_state=self.seed)
        pca.fit(X)
        self._pca = pca
        self._meta["explained_variance_ratio"] = [
            float(v) for v in pca.explained_variance_ratio_
        ]
        self._meta["final_loss"] = None
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("SphericalPCAEncoder must be fitted before transform().")
        emb = self._pca.transform(X).astype(np.float32)
        if self.normalize_sphere:
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            emb = emb / norms
        return np.ascontiguousarray(emb, dtype=np.float32)

    def save(self, path: Path) -> None:
        if self._pca is None:
            raise RuntimeError("SphericalPCAEncoder must be fitted before save().")
        np.savez(
            path,
            components=self._pca.components_,
            mean=self._pca.mean_,
            explained_variance_ratio=self._pca.explained_variance_ratio_,
        )

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)


def make_encoder_factory(
    encoder_name: str = "cebra",
    cebra_kwargs: dict[str, Any] | None = None,
    output_dimension: int = 3,
) -> Callable[[int], EmbeddingEncoder]:
    """Return a factory ``seed -> EmbeddingEncoder``."""
    name = encoder_name.lower()
    if name == "cebra":
        cfg = dict(DEFAULT_CEBRA_CONFIG)
        cfg["output_dimension"] = int(output_dimension)
        if cebra_kwargs:
            cfg.update(cebra_kwargs)
        return lambda seed: CEBRAEncoder(seed=seed, cebra_kwargs=cfg)
    if name in ("pca", "spherical_pca"):
        return lambda seed: SphericalPCAEncoder(
            output_dimension=output_dimension,
            seed=seed,
            normalize_sphere=(name == "spherical_pca" or name == "pca"),
        )
    raise ValueError(f"Unsupported encoder {encoder_name!r}; expected 'cebra' or 'pca'.")


# ---------------------------------------------------------------------------
# Subsampling, decoders, metrics & consistency
# ---------------------------------------------------------------------------

def subsample_segment_indices(
    segment_lengths: Sequence[int],
    max_samples: int | None,
    seed: int,
    segment_seeds: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically subsample balanced indices across concatenated segments.

    When ``segment_seeds`` is provided (e.g., global segment indices), each
    segment's subsampled offsets depend only on its own ID and quota, ensuring
    canonical test-point alignment across model seeds and CV strategies.

    Returns
    -------
    indices : np.ndarray (int64)
        Sorted indices into the concatenated array ``[0, sum(segment_lengths))``.
    local_seg_pos : np.ndarray (int64)
        Index into ``segment_lengths`` identifying which segment each chosen
        sample came from.
    """
    total = int(sum(segment_lengths))
    if total == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    if max_samples is None or total <= max_samples:
        idx = np.arange(total, dtype=np.int64)
        seg_pos = np.concatenate(
            [np.full(n, i, dtype=np.int64) for i, n in enumerate(segment_lengths)]
        )
        return idx, seg_pos

    n_segs = len(segment_lengths)
    # Allocate equal base quota per segment, then distribute remainder to longer segments.
    quotas = [min(n, max(1, max_samples // n_segs)) for n in segment_lengths]
    remaining = max_samples - sum(quotas)
    if remaining > 0:
        capacities = [n - q for n, q in zip(segment_lengths, quotas)]
        for i in np.argsort(capacities)[::-1]:
            if remaining <= 0:
                break
            add = min(capacities[i], remaining)
            quotas[i] += add
            remaining -= add

    chosen_idx: list[np.ndarray] = []
    chosen_pos: list[np.ndarray] = []
    offset = 0
    for i, (n, q) in enumerate(zip(segment_lengths, quotas)):
        seg_seed = int(segment_seeds[i]) if segment_seeds is not None else int(seed) + i * 9973
        rng = np.random.RandomState(seg_seed)
        if q >= n:
            take = np.arange(offset, offset + n, dtype=np.int64)
        else:
            take = np.sort(rng.choice(n, size=q, replace=False).astype(np.int64)) + offset
        chosen_idx.append(take)
        chosen_pos.append(np.full(len(take), i, dtype=np.int64))
        offset += n

    return np.concatenate(chosen_idx), np.concatenate(chosen_pos)


def _fit_and_predict_decoder(
    decoder_name: str,
    emb_train: np.ndarray,
    y_train: np.ndarray,
    emb_test: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit one fold-local decoder on training embeddings and predict on unseen test embeddings."""
    if decoder_name == "knn5_cosine":
        k = min(5, len(y_train))
        clf = KNeighborsClassifier(n_neighbors=k, metric="cosine")
        clf.fit(emb_train, y_train)
        pred = clf.predict(emb_test).astype(np.int64)
        prob = clf.predict_proba(emb_test).astype(np.float32) if hasattr(clf, "predict_proba") else None
        return pred, prob

    scaler = StandardScaler().fit(emb_train)
    x_tr = scaler.transform(emb_train)
    x_te = scaler.transform(emb_test)

    if decoder_name == "knn5":
        k = min(5, len(y_train))
        clf = KNeighborsClassifier(n_neighbors=k)
    elif decoder_name == "logreg":
        clf = LogisticRegression(max_iter=1000, random_state=int(seed))
    elif decoder_name == "svm_linear":
        clf = SVC(kernel="linear", C=1.0, decision_function_shape="ovo", cache_size=500)
    elif decoder_name == "svm_rbf":
        clf = SVC(kernel="rbf", C=1.0, gamma="scale", decision_function_shape="ovo", cache_size=500)
    else:
        raise ValueError(
            f"Unsupported decoder {decoder_name!r}; supported: {SUPPORTED_DECODERS}"
        )

    clf.fit(x_tr, y_train)
    pred = clf.predict(x_te).astype(np.int64)
    prob = None
    if hasattr(clf, "predict_proba"):
        try:
            prob = clf.predict_proba(x_te).astype(np.float32)
        except Exception:
            prob = None
    return pred, prob


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute complete classification metrics including balanced accuracy and macro-F1."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    if len(y_true) == 0:
        return {"n_samples": 0, "note": "no predictions"}

    counts = np.bincount(y_true, minlength=n_classes)
    present_classes = sorted(set(y_true.tolist()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bal_acc = (
            float(balanced_accuracy_score(y_true, y_pred))
            if len(present_classes) >= 2
            else None
        )
        macro_f1 = float(
            f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        )
        recalls = recall_score(
            y_true, y_pred, average=None, labels=labels, zero_division=0
        )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "majority_chance": float(counts.max() / len(y_true)),
        "uniform_chance": float(1.0 / n_classes),
        "class_counts": [int(c) for c in counts.tolist()],
        "per_class_recall": {
            str(class_names[i]): float(recalls[i]) for i in range(n_classes)
        },
        "confusion_matrix": cm.tolist(),
    }

    if n_classes == 2 and y_prob is not None and len(present_classes) == 2:
        try:
            probs = np.asarray(y_prob)
            pos_score = probs[:, 1] if probs.ndim == 2 and probs.shape[1] >= 2 else probs.ravel()
            out["roc_auc"] = float(roc_auc_score(y_true, pos_score))
        except Exception:
            out["roc_auc"] = None

    return out


def compute_unit_majority_vote_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit_ids: Sequence[str],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Aggregate sample-level predictions by majority vote within each recording/group.

    Only units whose ground-truth label is constant within the unit are included
    (e.g. every recording always has a single label; dyad groups have a single
    label for dyad-level AQ tasks, while state tasks vary within dyads).
    """
    by_unit: dict[str, list[int]] = collections.defaultdict(list)
    for idx, uid in enumerate(unit_ids):
        by_unit[str(uid)].append(idx)

    unit_true: list[int] = []
    unit_pred: list[int] = []
    skipped_mixed = 0
    for uid in sorted(by_unit, key=natural_sort_key):
        idxs = by_unit[uid]
        yt = y_true[idxs]
        if len(set(yt.tolist())) != 1:
            skipped_mixed += 1
            continue
        yp = y_pred[idxs]
        vals, cnts = np.unique(yp, return_counts=True)
        maj = int(vals[int(np.argmax(cnts))])
        unit_true.append(int(yt[0]))
        unit_pred.append(maj)

    if not unit_true:
        return {
            "n_units": 0,
            "skipped_mixed_label_units": skipped_mixed,
            "note": "labels vary within units (recording-level vote applies instead)",
        }

    metrics = compute_classification_metrics(
        np.array(unit_true, dtype=np.int64),
        np.array(unit_pred, dtype=np.int64),
        class_names,
    )
    metrics["n_units"] = len(unit_true)
    metrics["skipped_mixed_label_units"] = skipped_mixed
    return metrics


def compute_embedding_consistency(
    embeddings_by_seed: Sequence[np.ndarray],
    alpha: float = 1e-4,
) -> dict[str, Any]:
    """Compute across-seed embedding consistency via linear alignment R^2.

    Matches CEBRA's consistency metric: for every ordered pair of seeds
    ``(i, j)`` (``i != j``), fit a linear mapping ``E_i -> E_j`` and evaluate
    its R^2 on the aligned out-of-sample test embeddings.
    """
    n = len(embeddings_by_seed)
    if n < 2:
        return {"n_seeds": n, "mean_r2": None, "std_r2": None, "pairwise_r2": []}

    ref_shape = embeddings_by_seed[0].shape
    for emb in embeddings_by_seed:
        if emb.shape != ref_shape:
            return {
                "n_seeds": n,
                "mean_r2": None,
                "std_r2": None,
                "note": "embedding shapes differ across seeds",
            }

    scores: list[float] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            reg = Ridge(alpha=alpha).fit(embeddings_by_seed[i], embeddings_by_seed[j])
            pred = reg.predict(embeddings_by_seed[i])
            scores.append(float(r2_score(embeddings_by_seed[j], pred)))

    arr = np.array(scores, dtype=np.float64)
    return {
        "n_seeds": n,
        "mean_r2": float(arr.mean()),
        "std_r2": float(arr.std()),
        "min_r2": float(arr.min()),
        "max_r2": float(arr.max()),
        "variability": float(1.0 - arr.mean()),
    }


# ---------------------------------------------------------------------------
# Inductive CV execution engine (with checkpointing & transductive baseline)
# ---------------------------------------------------------------------------

def _pair_key(class_names: Sequence[str], a: int, b: int) -> str:
    return f"{class_names[a]}_vs_{class_names[b]}"


def run_inductive_cv(
    dataset: DatasetSpec,
    encoder_factory: Callable[[int], EmbeddingEncoder],
    out_dir: str | Path,
    cv_strategy: str = "logo",
    n_splits: int = 5,
    seeds: Sequence[int] = (0,),
    split_seed: int = 0,
    decoders: Sequence[str] = ("knn5", "logreg", "svm_linear"),
    max_train_eval_samples: int | None = 24000,
    max_test_eval_samples: int | None = 10000,
    compute_pairwise: bool | None = None,
    save_models: bool = False,
    save_embeddings: bool = False,
    compare_transductive: bool = False,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run strictly inductive grouped cross-validation with checkpointing.

    Parameters
    ----------
    dataset : DatasetSpec
        Preloaded EEG segments, labels, and group identifiers.
    encoder_factory : callable
        ``seed -> EmbeddingEncoder`` creating a fresh encoder per fold.
    out_dir : str or Path
        Directory where per-fold checkpoints, predictions, CSVs, and summaries
        are saved.
    cv_strategy : {'logo', 'group_kfold', 'stratified_group_kfold'}
        Outer grouped splitting scheme.
    n_splits : int
        Number of folds when using ``group_kfold`` or ``stratified_group_kfold``.
    seeds : sequence of int
        Model initialization seeds to run for stability assessment.
    decoders : sequence of str
        Decoders from ``SUPPORTED_DECODERS`` evaluated inside every fold.
    max_train_eval_samples, max_test_eval_samples : int or None
        Deterministic segment-balanced caps for fold decoder fitting/eval.
    compute_pairwise : bool or None
        Whether to compute fold-local binary pairwise 5-NN decoding for each
        pair of classes. Defaults to ``True`` when ``2 < n_classes <= 6``.
    save_models : bool
        Persist fold encoder weights (can be large for many folds).
    save_embeddings : bool
        Persist full out-of-sample test embeddings per fold.
    compare_transductive : bool
        Also run the legacy transductive protocol (global z-score + single
        encoder fit on all groups) on the exact same folds and report the
        leakage delta ``transductive - inductive``.
    force : bool
        Recompute already checkpointed folds instead of resuming.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for d in decoders:
        if d not in SUPPORTED_DECODERS:
            raise ValueError(f"Unsupported decoder {d!r}; choose from {SUPPORTED_DECODERS}")

    n_classes = len(dataset.class_names)
    if compute_pairwise is None:
        compute_pairwise = 2 < n_classes <= 6
    pairs = (
        [(a, b) for a in range(n_classes) for b in range(a + 1, n_classes)]
        if compute_pairwise and n_classes > 2
        else []
    )

    provenance = {
        "environment": collect_environment_provenance(),
        "task_name": dataset.task_name,
        "group_name": dataset.group_name,
        "class_names": list(dataset.class_names),
        "n_segments": len(dataset.segments),
        "n_groups": len({s.group_id for s in dataset.segments}),
        "total_samples": int(sum(s.data.shape[0] for s in dataset.segments if s.data is not None)),
        "cv_strategy": cv_strategy,
        "n_splits": int(n_splits),
        "seeds": [int(s) for s in seeds],
        "decoders": list(decoders),
        "max_train_eval_samples": max_train_eval_samples,
        "max_test_eval_samples": max_test_eval_samples,
        "compute_pairwise": bool(compute_pairwise),
        "dataset_metadata": dataset.metadata,
    }
    with open(out / "provenance.json", "w", encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=2)

    seed_summaries: dict[str, Any] = {}
    all_fold_rows: list[dict[str, Any]] = []
    oof_embeddings_by_seed: list[np.ndarray] = []
    oof_order_ref: np.ndarray | None = None

    # Fixed outer fold partition across model seeds so multi-seed runs isolate
    # initialization variance on identical held-out groups and test points.
    splits = build_cv_splits(
        dataset.segments, strategy=cv_strategy, n_splits=n_splits, seed=split_seed
    )

    for seed in [int(s) for s in seeds]:
        seed_dir = out / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        if verbose:
            print(
                f"[inductive-cv] seed={seed} strategy={cv_strategy} folds={len(splits)} "
                f"segments={len(dataset.segments)} groups={provenance['n_groups']}",
                flush=True,
            )

        pooled_true: list[np.ndarray] = []
        pooled_seg_idx: list[np.ndarray] = []
        pooled_preds: dict[str, list[np.ndarray]] = {d: [] for d in decoders}
        pooled_probs: dict[str, list[np.ndarray]] = {d: [] for d in decoders}
        has_probs: dict[str, bool] = {d: True for d in decoders}
        pooled_pair_true: dict[str, list[np.ndarray]] = {
            _pair_key(dataset.class_names, a, b): [] for a, b in pairs
        }
        pooled_pair_pred: dict[str, list[np.ndarray]] = {
            _pair_key(dataset.class_names, a, b): [] for a, b in pairs
        }
        pooled_test_emb_parts: list[np.ndarray] = []
        pooled_eval_keys: list[np.ndarray] = []
        fold_records: list[dict[str, Any]] = []

        for fold_idx, (tr_seg_indices, te_seg_indices) in enumerate(splits):
            fold_dir = seed_dir / f"fold{fold_idx:03d}"
            metrics_path = fold_dir / "fold_metrics.json"
            preds_path = fold_dir / "predictions.npz"

            train_groups = sorted(
                {dataset.segments[i].group_id for i in tr_seg_indices},
                key=natural_sort_key,
            )
            test_groups = sorted(
                {dataset.segments[i].group_id for i in te_seg_indices},
                key=natural_sort_key,
            )

            # Defensive group-disjointness check before every fold.
            assert set(train_groups).isdisjoint(set(test_groups)), (
                f"Leakage in fold {fold_idx}: shared groups {set(train_groups) & set(test_groups)}"
            )

            if metrics_path.exists() and preds_path.exists() and not force:
                with open(metrics_path, "r", encoding="utf-8") as fh:
                    f_meta = json.load(fh)
                if verbose:
                    print(
                        f"  [seed={seed} fold={fold_idx:02d}/{len(splits)}] "
                        f"SKIP (resumed checkpoint, test_groups={test_groups})",
                        flush=True,
                    )
                fold_records.append(f_meta)
                if not f_meta.get("skipped", False):
                    npz = np.load(preds_path)
                    pooled_true.append(npz["y_true"])
                    pooled_seg_idx.append(npz["seg_idx"])
                    pooled_test_emb_parts.append(npz["test_embedding_sub"])
                    pooled_eval_keys.append(npz["eval_key"])
                    for d in decoders:
                        pooled_preds[d].append(npz[f"pred_{d}"])
                        if f"prob_{d}" in npz:
                            pooled_probs[d].append(npz[f"prob_{d}"])
                        else:
                            has_probs[d] = False
                    for a, b in pairs:
                        pk = _pair_key(dataset.class_names, a, b)
                        if f"pair_true_{pk}" in npz and f"pair_pred_{pk}" in npz:
                            pooled_pair_true[pk].append(npz[f"pair_true_{pk}"])
                            pooled_pair_pred[pk].append(npz[f"pair_pred_{pk}"])
                continue

            fold_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()

            # Check whether training fold contains >= 2 distinct classes.
            train_classes = sorted({dataset.segments[i].label for i in tr_seg_indices})
            if len(train_classes) < 2:
                f_meta = {
                    "seed": seed,
                    "fold": fold_idx,
                    "skipped": True,
                    "reason": f"training fold has only {len(train_classes)} class(es)",
                    "train_groups": train_groups,
                    "test_groups": test_groups,
                }
                np.savez_compressed(preds_path, y_true=np.empty(0, dtype=np.int64))
                with open(metrics_path, "w", encoding="utf-8") as fh:
                    json.dump(f_meta, fh, indent=2)
                fold_records.append(f_meta)
                continue

            # 1) Fold-local channel z-scoring fitted STRICTLY on training segments.
            train_raw_arrays = [dataset.segments[i].data for i in tr_seg_indices]
            mean_tr, std_tr = fit_channel_scaler(train_raw_arrays)  # type: ignore[arg-type]
            X_tr, y_tr, tr_lengths = _concat_normalized(
                dataset.segments, tr_seg_indices, mean_tr, std_tr
            )
            X_te, y_te, te_lengths = _concat_normalized(
                dataset.segments, te_seg_indices, mean_tr, std_tr
            )

            # 2) Train fresh encoder strictly on training fold, transform out-of-sample.
            encoder = encoder_factory(seed)
            encoder.fit(X_tr, y_tr)
            emb_tr = encoder.transform(X_tr)
            emb_te = encoder.transform(X_te)
            enc_meta = encoder.metadata()
            train_seconds = time.time() - t0

            if save_models:
                ext = ".pt" if enc_meta.get("encoder_type") == "cebra" else ".npz"
                encoder.save(fold_dir / f"model{ext}")
            if save_embeddings:
                np.save(fold_dir / "test_embedding.npy", emb_te.astype(np.float32))

            # Release raw normalized inputs promptly to keep peak RAM low.
            del X_tr, X_te

            # 3) Deterministic segment-balanced subsampling for fold-local decoding.
            # Test indices depend only on global segment IDs so multi-seed runs
            # align point-for-point for out-of-sample consistency scoring.
            tr_sub, _ = subsample_segment_indices(
                tr_lengths,
                max_train_eval_samples,
                seed=fold_idx * 10007 + 1,
                segment_seeds=[100000 + i for i in tr_seg_indices],
            )
            te_sub, te_local_pos = subsample_segment_indices(
                te_lengths,
                max_test_eval_samples,
                seed=fold_idx * 10007 + 2,
                segment_seeds=[200000 + i for i in te_seg_indices],
            )
            te_global_seg_idx = np.array(
                [te_seg_indices[p] for p in te_local_pos], dtype=np.int64
            )
            # Compute deterministic within-segment sample offsets to align seeds cleanly.
            te_offsets = np.cumsum([0] + list(te_lengths[:-1]))
            te_within_seg = te_sub - te_offsets[te_local_pos]
            eval_key = te_global_seg_idx * (10**9) + te_within_seg

            E_tr, Y_tr = emb_tr[tr_sub], y_tr[tr_sub]
            E_te, Y_te = emb_te[te_sub], y_te[te_sub]

            # 4) Fit each fold-local decoder on E_tr and predict strictly on E_te.
            fold_dec_metrics: dict[str, Any] = {}
            npz_payload: dict[str, Any] = {
                "y_true": Y_te,
                "seg_idx": te_global_seg_idx,
                "test_embedding_sub": E_te.astype(np.float32),
                "eval_key": eval_key.astype(np.int64),
            }
            for d in decoders:
                pred, prob = _fit_and_predict_decoder(d, E_tr, Y_tr, E_te, seed=seed)
                npz_payload[f"pred_{d}"] = pred
                if prob is not None:
                    npz_payload[f"prob_{d}"] = prob
                    pooled_probs[d].append(prob)
                else:
                    has_probs[d] = False
                pooled_preds[d].append(pred)
                fold_dec_metrics[d] = compute_classification_metrics(
                    Y_te, pred, dataset.class_names, y_prob=prob
                )

            # 5) Optional pairwise binary decoding (e.g. speak vs listen / rest).
            fold_pairwise: dict[str, Any] = {}
            for a, b in pairs:
                pk = _pair_key(dataset.class_names, a, b)
                m_tr = (Y_tr == a) | (Y_tr == b)
                m_te = (Y_te == a) | (Y_te == b)
                if m_tr.sum() < 2 or m_te.sum() == 0:
                    continue
                y_tr_bin = (Y_tr[m_tr] == b).astype(np.int64)
                y_te_bin = (Y_te[m_te] == b).astype(np.int64)
                if len(set(y_tr_bin.tolist())) < 2:
                    continue
                p_bin, _ = _fit_and_predict_decoder(
                    "knn5", E_tr[m_tr], y_tr_bin, E_te[m_te], seed=seed
                )
                npz_payload[f"pair_true_{pk}"] = y_te_bin
                npz_payload[f"pair_pred_{pk}"] = p_bin
                pooled_pair_true[pk].append(y_te_bin)
                pooled_pair_pred[pk].append(p_bin)
                fold_pairwise[pk] = compute_classification_metrics(
                    y_te_bin, p_bin, [dataset.class_names[a], dataset.class_names[b]]
                )

            pooled_true.append(Y_te)
            pooled_seg_idx.append(te_global_seg_idx)
            pooled_test_emb_parts.append(E_te.astype(np.float32))
            pooled_eval_keys.append(eval_key.astype(np.int64))

            # Persist predictions BEFORE fold_metrics.json so fold_metrics.json is the commit marker.
            np.savez_compressed(preds_path, **npz_payload)
            f_meta = {
                "seed": seed,
                "fold": fold_idx,
                "skipped": False,
                "train_groups": train_groups,
                "test_groups": test_groups,
                "n_train_segments": len(tr_seg_indices),
                "n_test_segments": len(te_seg_indices),
                "n_train_samples_total": int(len(y_tr)),
                "n_test_samples_total": int(len(y_te)),
                "n_train_eval_samples": int(len(Y_tr)),
                "n_test_eval_samples": int(len(Y_te)),
                "train_seconds": round(train_seconds, 2),
                "encoder": enc_meta,
                "decoders": fold_dec_metrics,
                "pairwise": fold_pairwise,
            }
            with open(metrics_path, "w", encoding="utf-8") as fh:
                json.dump(f_meta, fh, indent=2)
            fold_records.append(f_meta)

            if verbose:
                primary_dec = decoders[0]
                p_acc = fold_dec_metrics[primary_dec]["accuracy"]
                print(
                    f"  [seed={seed} fold={fold_idx:02d}/{len(splits)}] "
                    f"test={test_groups} {primary_dec}_acc={p_acc:.4f} "
                    f"({train_seconds:.1f}s, dev={enc_meta.get('resolved_device')})",
                    flush=True,
                )

            del emb_tr, emb_te, encoder

        # ---- Aggregate pooled out-of-fold results for this seed ----
        if not pooled_true:
            raise RuntimeError(f"All folds were skipped for seed {seed}; no OOF predictions.")

        y_true_oof = np.concatenate(pooled_true, axis=0)
        seg_idx_oof = np.concatenate(pooled_seg_idx, axis=0)
        seg_ids_oof = [dataset.segments[i].segment_id for i in seg_idx_oof]
        grp_ids_oof = [dataset.segments[i].group_id for i in seg_idx_oof]

        # Reorder pooled OOF test embeddings canonically by eval_key for across-seed consistency.
        eval_keys_oof = np.concatenate(pooled_eval_keys, axis=0)
        emb_oof_raw = np.concatenate(pooled_test_emb_parts, axis=0)
        order = np.argsort(eval_keys_oof)
        eval_keys_sorted = eval_keys_oof[order]
        emb_oof_sorted = emb_oof_raw[order]
        if oof_order_ref is None:
            oof_order_ref = eval_keys_sorted
            oof_embeddings_by_seed.append(emb_oof_sorted)
        elif np.array_equal(eval_keys_sorted, oof_order_ref):
            oof_embeddings_by_seed.append(emb_oof_sorted)

        seed_dec_summary: dict[str, Any] = {}
        for d in decoders:
            y_pred_oof = np.concatenate(pooled_preds[d], axis=0)
            y_prob_oof = (
                np.concatenate(pooled_probs[d], axis=0)
                if has_probs[d] and len(pooled_probs[d]) == len(pooled_preds[d])
                else None
            )
            pooled_m = compute_classification_metrics(
                y_true_oof, y_pred_oof, dataset.class_names, y_prob=y_prob_oof
            )
            seg_vote_m = compute_unit_majority_vote_metrics(
                y_true_oof, y_pred_oof, seg_ids_oof, dataset.class_names
            )
            grp_vote_m = compute_unit_majority_vote_metrics(
                y_true_oof, y_pred_oof, grp_ids_oof, dataset.class_names
            )
            fold_accs = [
                f["decoders"][d]["accuracy"]
                for f in fold_records
                if not f.get("skipped") and d in f.get("decoders", {})
            ]
            fold_bals = [
                f["decoders"][d]["balanced_accuracy"]
                for f in fold_records
                if not f.get("skipped")
                and d in f.get("decoders", {})
                and f["decoders"][d]["balanced_accuracy"] is not None
            ]
            seed_dec_summary[d] = {
                "pooled_oof": pooled_m,
                "recording_majority_vote": seg_vote_m,
                "group_majority_vote": grp_vote_m,
                "per_fold_accuracy_mean": float(np.mean(fold_accs)) if fold_accs else None,
                "per_fold_accuracy_std": float(np.std(fold_accs)) if fold_accs else None,
                "per_fold_balanced_accuracy_mean": float(np.mean(fold_bals)) if fold_bals else None,
                "per_fold_balanced_accuracy_std": float(np.std(fold_bals)) if fold_bals else None,
            }

        seed_pairwise_summary: dict[str, Any] = {}
        for a, b in pairs:
            pk = _pair_key(dataset.class_names, a, b)
            if pooled_pair_true[pk]:
                yt_p = np.concatenate(pooled_pair_true[pk], axis=0)
                yp_p = np.concatenate(pooled_pair_pred[pk], axis=0)
                seed_pairwise_summary[pk] = compute_classification_metrics(
                    yt_p, yp_p, [dataset.class_names[a], dataset.class_names[b]]
                )

        seed_summaries[str(seed)] = {
            "seed": seed,
            "n_folds_total": len(splits),
            "n_folds_completed": sum(1 for f in fold_records if not f.get("skipped")),
            "n_folds_skipped": sum(1 for f in fold_records if f.get("skipped")),
            "decoders": seed_dec_summary,
            "pairwise_knn5_oof": seed_pairwise_summary,
            "total_train_seconds": round(
                sum(float(f.get("train_seconds", 0.0)) for f in fold_records), 2
            ),
        }

        for f in fold_records:
            row: dict[str, Any] = {
                "seed": seed,
                "fold": f["fold"],
                "skipped": f.get("skipped", False),
                "test_groups": ";".join(f.get("test_groups", [])),
                "n_train_eval": f.get("n_train_eval_samples"),
                "n_test_eval": f.get("n_test_eval_samples"),
                "train_seconds": f.get("train_seconds"),
                "resolved_device": f.get("encoder", {}).get("resolved_device"),
                "final_loss": f.get("encoder", {}).get("final_loss"),
            }
            for d in decoders:
                dm = f.get("decoders", {}).get(d, {})
                row[f"{d}_accuracy"] = dm.get("accuracy")
                row[f"{d}_balanced_accuracy"] = dm.get("balanced_accuracy")
                row[f"{d}_macro_f1"] = dm.get("macro_f1")
            all_fold_rows.append(row)

    # ---- Across-seed summary ----
    aggregate_by_decoder: dict[str, Any] = {}
    for d in decoders:
        accs = [seed_summaries[str(s)]["decoders"][d]["pooled_oof"]["accuracy"] for s in seeds]
        bals = [
            seed_summaries[str(s)]["decoders"][d]["pooled_oof"]["balanced_accuracy"]
            for s in seeds
            if seed_summaries[str(s)]["decoders"][d]["pooled_oof"]["balanced_accuracy"] is not None
        ]
        f1s = [seed_summaries[str(s)]["decoders"][d]["pooled_oof"]["macro_f1"] for s in seeds]
        rec_accs = [
            seed_summaries[str(s)]["decoders"][d]["recording_majority_vote"]["accuracy"]
            for s in seeds
            if "accuracy" in seed_summaries[str(s)]["decoders"][d]["recording_majority_vote"]
        ]
        grp_accs = [
            seed_summaries[str(s)]["decoders"][d]["group_majority_vote"]["accuracy"]
            for s in seeds
            if "accuracy" in seed_summaries[str(s)]["decoders"][d]["group_majority_vote"]
        ]
        first_oof = seed_summaries[str(seeds[0])]["decoders"][d]["pooled_oof"]
        aggregate_by_decoder[d] = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "balanced_accuracy_mean": float(np.mean(bals)) if bals else None,
            "balanced_accuracy_std": float(np.std(bals)) if bals else None,
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "recording_vote_accuracy_mean": float(np.mean(rec_accs)) if rec_accs else None,
            "group_vote_accuracy_mean": float(np.mean(grp_accs)) if grp_accs else None,
            "majority_chance": first_oof["majority_chance"],
            "uniform_chance": first_oof["uniform_chance"],
        }

    consistency = compute_embedding_consistency(oof_embeddings_by_seed)

    # ---- Optional legacy transductive baseline comparison ----
    transductive_cmp: dict[str, Any] | None = None
    if compare_transductive:
        transductive_cmp = run_transductive_baseline(
            dataset=dataset,
            encoder_factory=encoder_factory,
            cv_strategy=cv_strategy,
            n_splits=n_splits,
            seed=int(seeds[0]),
            split_seed=split_seed,
            decoders=decoders,
            max_train_eval_samples=max_train_eval_samples,
            max_test_eval_samples=max_test_eval_samples,
        )
        # Attach explicit transductive - inductive leakage deltas.
        deltas: dict[str, Any] = {}
        ref_ind = seed_summaries[str(seeds[0])]["decoders"]
        for d in decoders:
            tr_m = transductive_cmp["decoders"][d]["pooled_oof"]
            in_m = ref_ind[d]["pooled_oof"]
            deltas[d] = {
                "accuracy_delta": float(tr_m["accuracy"] - in_m["accuracy"]),
                "balanced_accuracy_delta": (
                    float(tr_m["balanced_accuracy"] - in_m["balanced_accuracy"])
                    if tr_m["balanced_accuracy"] is not None
                    and in_m["balanced_accuracy"] is not None
                    else None
                ),
                "macro_f1_delta": float(tr_m["macro_f1"] - in_m["macro_f1"]),
            }
        transductive_cmp["transductive_minus_inductive"] = deltas

    summary: dict[str, Any] = {
        "evaluation_protocol": "inductive_grouped_cv",
        "task_name": dataset.task_name,
        "group_name": dataset.group_name,
        "class_names": list(dataset.class_names),
        "cv_strategy": cv_strategy,
        "n_splits": int(n_splits),
        "seeds": [int(s) for s in seeds],
        "n_segments": len(dataset.segments),
        "n_groups": provenance["n_groups"],
        "aggregate_across_seeds": aggregate_by_decoder,
        "out_of_sample_embedding_consistency": consistency,
        "by_seed": seed_summaries,
        "transductive_comparison": transductive_cmp,
        "provenance": provenance["environment"],
    }

    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    if all_fold_rows:
        fieldnames = list(all_fold_rows[0].keys())
        with open(out / "fold_metrics.csv", "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_fold_rows)

    md_text = format_summary_markdown(summary)
    (out / "inductive_cv_summary.md").write_text(md_text, encoding="utf-8")

    return summary


def run_transductive_baseline(
    dataset: DatasetSpec,
    encoder_factory: Callable[[int], EmbeddingEncoder],
    cv_strategy: str = "logo",
    n_splits: int = 5,
    seed: int = 0,
    split_seed: int = 0,
    decoders: Sequence[str] = ("knn5", "logreg", "svm_linear"),
    max_train_eval_samples: int | None = 24000,
    max_test_eval_samples: int | None = 10000,
) -> dict[str, Any]:
    """Legacy transductive baseline (global z-score + single encoder on all groups).

    Provided strictly for side-by-side comparison against ``run_inductive_cv``
    on identical folds so researchers can directly measure transductive leakage.
    """
    all_raw = [seg.data for seg in dataset.segments]
    mean_all, std_all = fit_channel_scaler(all_raw)  # type: ignore[arg-type]
    X_all, y_all, lengths = _concat_normalized(
        dataset.segments, list(range(len(dataset.segments))), mean_all, std_all
    )
    offsets = np.cumsum([0] + lengths)

    t0 = time.time()
    encoder = encoder_factory(seed)
    encoder.fit(X_all, y_all)
    emb_all = encoder.transform(X_all)
    enc_meta = encoder.metadata()
    train_seconds = time.time() - t0
    del X_all

    splits = build_cv_splits(
        dataset.segments, strategy=cv_strategy, n_splits=n_splits, seed=split_seed
    )
    pooled_true: list[np.ndarray] = []
    pooled_preds: dict[str, list[np.ndarray]] = {d: [] for d in decoders}
    pooled_probs: dict[str, list[np.ndarray]] = {d: [] for d in decoders}
    has_probs: dict[str, bool] = {d: True for d in decoders}

    for fold_idx, (tr_seg_indices, te_seg_indices) in enumerate(splits):
        train_classes = {dataset.segments[i].label for i in tr_seg_indices}
        if len(train_classes) < 2:
            continue
        tr_lengths = [lengths[i] for i in tr_seg_indices]
        te_lengths = [lengths[i] for i in te_seg_indices]

        E_tr_full = np.concatenate(
            [emb_all[offsets[i] : offsets[i + 1]] for i in tr_seg_indices], axis=0
        )
        Y_tr_full = np.concatenate(
            [y_all[offsets[i] : offsets[i + 1]] for i in tr_seg_indices], axis=0
        )
        E_te_full = np.concatenate(
            [emb_all[offsets[i] : offsets[i + 1]] for i in te_seg_indices], axis=0
        )
        Y_te_full = np.concatenate(
            [y_all[offsets[i] : offsets[i + 1]] for i in te_seg_indices], axis=0
        )

        tr_sub, _ = subsample_segment_indices(
            tr_lengths,
            max_train_eval_samples,
            seed=fold_idx * 10007 + 1,
            segment_seeds=[100000 + i for i in tr_seg_indices],
        )
        te_sub, _ = subsample_segment_indices(
            te_lengths,
            max_test_eval_samples,
            seed=fold_idx * 10007 + 2,
            segment_seeds=[200000 + i for i in te_seg_indices],
        )
        E_tr, Y_tr = E_tr_full[tr_sub], Y_tr_full[tr_sub]
        E_te, Y_te = E_te_full[te_sub], Y_te_full[te_sub]

        pooled_true.append(Y_te)
        for d in decoders:
            pred, prob = _fit_and_predict_decoder(d, E_tr, Y_tr, E_te, seed=seed)
            pooled_preds[d].append(pred)
            if prob is not None:
                pooled_probs[d].append(prob)
            else:
                has_probs[d] = False

    y_true_oof = np.concatenate(pooled_true, axis=0)
    dec_res: dict[str, Any] = {}
    for d in decoders:
        y_pred_oof = np.concatenate(pooled_preds[d], axis=0)
        y_prob_oof = (
            np.concatenate(pooled_probs[d], axis=0)
            if has_probs[d] and len(pooled_probs[d]) == len(pooled_preds[d])
            else None
        )
        dec_res[d] = {
            "pooled_oof": compute_classification_metrics(
                y_true_oof, y_pred_oof, dataset.class_names, y_prob=y_prob_oof
            )
        }

    return {
        "evaluation_protocol": "transductive_grouped_decoder_only",
        "seed": int(seed),
        "train_seconds": round(train_seconds, 2),
        "encoder": enc_meta,
        "decoders": dec_res,
    }


# ---------------------------------------------------------------------------
# Reporting & plots
# ---------------------------------------------------------------------------

def format_summary_markdown(summary: dict[str, Any]) -> str:
    """Format an inductive CV summary dictionary into a concise Markdown report."""
    lines = [
        f"# Inductive Grouped CV Report — `{summary['task_name']}`",
        "",
        f"- **Protocol:** Strictly inductive (fold-local z-score + fold-local encoder training + out-of-sample projection)",
        f"- **CV strategy:** `{summary['cv_strategy']}` grouped by `{summary['group_name']}` "
        f"({summary['n_groups']} groups, {summary['n_segments']} segments)",
        f"- **Classes ({len(summary['class_names'])}):** {', '.join(summary['class_names'])}",
        f"- **Seeds:** {summary['seeds']}",
        "",
        "## Pooled Out-of-Fold Decoding Performance (Across Seeds)",
        "",
        "| Decoder | Accuracy (mean ± SD) | Balanced Acc (mean ± SD) | Macro-F1 (mean ± SD) | Recording Vote Acc | Majority Chance |",
        "|---|---|---|---|---|---|",
    ]
    for dec, m in summary["aggregate_across_seeds"].items():
        bal = (
            f"{m['balanced_accuracy_mean']:.4f} ± {m['balanced_accuracy_std']:.4f}"
            if m["balanced_accuracy_mean"] is not None
            else "n/a"
        )
        rec = (
            f"{m['recording_vote_accuracy_mean']:.4f}"
            if m["recording_vote_accuracy_mean"] is not None
            else "n/a"
        )
        lines.append(
            f"| `{dec}` | {m['accuracy_mean']:.4f} ± {m['accuracy_std']:.4f} | "
            f"{bal} | {m['macro_f1_mean']:.4f} ± {m['macro_f1_std']:.4f} | "
            f"{rec} | {m['majority_chance']:.4f} |"
        )

    cons = summary.get("out_of_sample_embedding_consistency") or {}
    if cons.get("mean_r2") is not None:
        lines += [
            "",
            "## Multi-Seed Out-of-Sample Embedding Consistency",
            "",
            f"- Mean linear-alignment $R^2$ across {cons['n_seeds']} seeds: "
            f"**{cons['mean_r2']:.4f} ± {cons['std_r2']:.4f}** "
            f"(variability = {cons['variability']:.4f})",
        ]

    # Pairwise summary from first seed if present
    first_seed = str(summary["seeds"][0])
    pw = summary["by_seed"][first_seed].get("pairwise_knn5_oof") or {}
    if pw:
        lines += [
            "",
            f"## Pairwise Inductive 5-NN Decoding (seed {first_seed})",
            "",
            "| Pair | Accuracy | Balanced Acc | Majority Chance |",
            "|---|---|---|---|",
        ]
        for pair_name, pm in pw.items():
            bal = f"{pm['balanced_accuracy']:.4f}" if pm["balanced_accuracy"] is not None else "n/a"
            lines.append(
                f"| `{pair_name}` | {pm['accuracy']:.4f} | {bal} | {pm['majority_chance']:.4f} |"
            )

    tr_cmp = summary.get("transductive_comparison")
    if tr_cmp:
        lines += [
            "",
            f"## Transductive vs. Inductive Comparison (seed {tr_cmp['seed']})",
            "",
            "| Decoder | Inductive Acc | Transductive Acc | Leakage Δ (Trans − Ind) | Inductive Bal Acc | Transductive Bal Acc |",
            "|---|---|---|---|---|---|",
        ]
        ref_ind = summary["by_seed"][str(tr_cmp["seed"])]["decoders"]
        for dec, delta in tr_cmp["transductive_minus_inductive"].items():
            in_m = ref_ind[dec]["pooled_oof"]
            tr_m = tr_cmp["decoders"][dec]["pooled_oof"]
            in_b = f"{in_m['balanced_accuracy']:.4f}" if in_m["balanced_accuracy"] is not None else "n/a"
            tr_b = f"{tr_m['balanced_accuracy']:.4f}" if tr_m["balanced_accuracy"] is not None else "n/a"
            lines.append(
                f"| `{dec}` | {in_m['accuracy']:.4f} | {tr_m['accuracy']:.4f} | "
                f"{delta['accuracy_delta']:+.4f} | {in_b} | {tr_b} |"
            )

    return "\n".join(lines) + "\n"


def save_summary_figures(summary: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Save confusion matrix and optional transductive-vs-inductive comparison figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    created: list[Path] = []
    first_seed = str(summary["seeds"][0])
    decoders = list(summary["aggregate_across_seeds"].keys())
    primary_dec = decoders[0]
    class_names = summary["class_names"]

    # 1. Confusion matrix for primary decoder (first seed)
    oof = summary["by_seed"][first_seed]["decoders"][primary_dec]["pooled_oof"]
    cm = np.asarray(oof["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    bal_str = (
        f"bal={oof['balanced_accuracy']:.3f}"
        if oof["balanced_accuracy"] is not None
        else "bal=n/a"
    )
    ax.set_title(
        f"Inductive {summary['cv_strategy']} ({primary_dec}, seed {first_seed})\n"
        f"acc={oof['accuracy']:.3f}  {bal_str}  chance={oof['majority_chance']:.3f}",
        fontsize=10,
    )
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j,
                i,
                f"{cm_norm[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm_norm[i, j] > 0.5 else "black",
            )
    fig.colorbar(im, ax=ax, label="Row-normalized share")
    fig.tight_layout()
    cm_path = out / f"inductive_confusion_{primary_dec}.png"
    fig.savefig(cm_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    created.append(cm_path)

    # 2. Optional Inductive vs Transductive bar chart
    tr_cmp = summary.get("transductive_comparison")
    if tr_cmp:
        ref_ind = summary["by_seed"][str(tr_cmp["seed"])]["decoders"]
        xs = np.arange(len(decoders))
        width = 0.36
        ind_vals = [
            ref_ind[d]["pooled_oof"]["balanced_accuracy"]
            or ref_ind[d]["pooled_oof"]["accuracy"]
            for d in decoders
        ]
        tr_vals = [
            tr_cmp["decoders"][d]["pooled_oof"]["balanced_accuracy"]
            or tr_cmp["decoders"][d]["pooled_oof"]["accuracy"]
            for d in decoders
        ]
        fig, ax = plt.subplots(figsize=(max(6.2, 1.8 * len(decoders) + 2.0), 4.2))
        ax.bar(xs - width / 2, ind_vals, width, label="Inductive (leakage-free)", color="#0173B2")
        ax.bar(xs + width / 2, tr_vals, width, label="Transductive (legacy)", color="#DE8F05")
        chance = ref_ind[primary_dec]["pooled_oof"]["uniform_chance"]
        ax.axhline(chance, ls="--", color="#666666", lw=1.2, label=f"Uniform chance ({chance:.2f})")
        ax.set_xticks(xs)
        ax.set_xticklabels(decoders)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Pooled OOF Balanced Accuracy")
        ax.set_title(f"Inductive vs. Transductive Decoding — {summary['task_name']}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        cmp_path = out / "inductive_vs_transductive.png"
        fig.savefig(cmp_path, dpi=200, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        created.append(cmp_path)

    return created
