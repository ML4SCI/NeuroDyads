"""
tests/synthetic_data.py
=======================
Controllable synthetic dyadic EEG generators for automated testing and
leakage-control benchmarking in NeuroDyads (without needing private clinical
EDF recordings or demographic spreadsheets).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def generate_synthetic_eeg(
    n_times: int,
    n_channels: int,
    sfreq: float = 250.0,
    seed: int = 0,
    class_vector: np.ndarray | None = None,
    identity_vector: np.ndarray | None = None,
    alpha_amp: float = 0.4,
    noise_std: float = 0.5,
) -> np.ndarray:
    """Generate a synthetic ``(n_channels, n_times)`` EEG array with 1/f-like + oscillatory content.

    Parameters
    ----------
    class_vector : np.ndarray of shape (n_channels,), optional
        Shared spatial pattern injected across recordings of the same class.
    identity_vector : np.ndarray of shape (n_channels,), optional
        Dyad- or participant-specific spatial signature (confound).
    """
    rng = np.random.RandomState(int(seed))
    t = np.arange(n_times, dtype=np.float64) / float(sfreq)

    # Colored-ish background noise (smooth AR(1) approximation of 1/f EEG)
    white = rng.randn(n_channels, n_times) * noise_std
    bg = np.empty_like(white)
    bg[:, 0] = white[:, 0]
    for i in range(1, n_times):
        bg[:, i] = 0.85 * bg[:, i - 1] + 0.52 * white[:, i]

    # Oscillatory alpha (10 Hz) + theta (6 Hz) rhythms
    phase_a = rng.uniform(0, 2 * np.pi, size=(n_channels, 1))
    phase_t = rng.uniform(0, 2 * np.pi, size=(n_channels, 1))
    osc = alpha_amp * np.sin(2 * np.pi * 10.0 * t[None, :] + phase_a) + (
        0.25 * alpha_amp * np.sin(2 * np.pi * 6.0 * t[None, :] + phase_t)
    )

    sig = bg + osc
    if class_vector is not None:
        # Modulate shared spatial pattern smoothly in time so it is detectable per sample
        envelope = 1.0 + 0.2 * np.sin(2 * np.pi * 2.0 * t[None, :])
        sig = sig + class_vector[:, None] * envelope
    if identity_vector is not None:
        sig = sig + identity_vector[:, None]

    return sig.astype(np.float32)


def write_synthetic_dyad_manifest_dataset(
    root_dir: str | Path,
    n_dyads: int = 6,
    n_channels: int = 16,
    n_times: int = 300,
    sfreq: float = 250.0,
    regime: str = "shared_signal",
    include_flagged: bool = True,
    include_daq7: bool = False,
    include_alphanumeric_dyad18: bool = True,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Create a synthetic speaker-first ``.npy`` dataset + ``fullband250_manifest.csv``.

    Regimes
    -------
    - ``shared_signal``: Strong shared spatial signature for Low vs High |dAQ|
      (generalizes across unseen dyads).
    - ``identity_confound``: Strong orthogonal per-dyad signature with zero
      shared class signal (exposes transductive leakage vs inductive chance).
    - ``null_noise``: Pure background noise.
    """
    if regime not in ("shared_signal", "identity_confound", "null_noise"):
        raise ValueError(f"Unknown regime {regime!r}")

    out = Path(root_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(int(seed))

    # Shared class axis for shared_signal regime
    shared_axis = rng.randn(n_channels)
    shared_axis /= np.linalg.norm(shared_axis) + 1e-12

    dyad_specs: list[dict[str, Any]] = []
    for idx in range(n_dyads):
        if include_alphanumeric_dyad18 and idx == 0:
            dyad_id = "18"
            p1, p2 = "59a", "59b"
        else:
            dyad_id = str(10 + idx)
            p1, p2 = str(200 + 2 * idx), str(201 + 2 * idx)
        mag = idx % 2
        abs_daq = (idx % 3) if mag == 0 else (3 + (idx % 3))
        if mag == 0:
            abs_daq = idx % 2  # {0, 1}
        else:
            abs_daq = 2 + (idx % 4)  # {2, 3, 4, 5}
        dyad_specs.append(
            {
                "dyad_id": dyad_id,
                "p1": p1,
                "p2": p2,
                "mag": mag,
                "abs_daq": abs_daq,
                "flagged": False,
            }
        )

    if include_daq7:
        dyad_specs.append(
            {
                "dyad_id": "33",
                "p1": "300",
                "p2": "301",
                "mag": 1,
                "abs_daq": 7,
                "flagged": False,
            }
        )

    if include_flagged:
        dyad_specs.append(
            {
                "dyad_id": "38",
                "p1": "98",
                "p2": "99",
                "mag": 1,
                "abs_daq": 4,
                "flagged": True,
            }
        )

    manifest_cols = [
        "output_npy",
        "dyad_id",
        "speaker_id",
        "listener_id",
        "pair_id",
        "speaker_aq",
        "listener_aq",
        "abs_daq",
        "aq_magnitude",
        "aq_mag_label",
        "n_channels",
        "n_times",
        "sfreq",
        "duration_sec",
        "flagged",
        "notes",
    ]
    rows: list[dict[str, Any]] = []

    for d_idx, spec in enumerate(dyad_specs):
        dyad_vec = np.zeros(n_channels, dtype=np.float64)
        if regime == "identity_confound":
            # Distinct per-dyad channel fingerprint
            dyad_vec = rng.randn(n_channels)
            dyad_vec = (dyad_vec / (np.linalg.norm(dyad_vec) + 1e-12)) * 4.0

        cls_vec = None
        if regime == "shared_signal":
            sign = 1.0 if spec["mag"] == 1 else -1.0
            cls_vec = shared_axis * (3.0 * sign)

        for pair_idx, (spk, lst) in enumerate(
            [(spec["p1"], spec["p2"]), (spec["p2"], spec["p1"])]
        ):
            arr = generate_synthetic_eeg(
                n_times=n_times,
                n_channels=n_channels,
                sfreq=sfreq,
                seed=seed * 1000 + d_idx * 10 + pair_idx,
                class_vector=cls_vec,
                identity_vector=dyad_vec if regime == "identity_confound" else None,
            )
            fname = f"fullband250_dyad{spec['dyad_id']}_spk{spk}-lst{lst}_mag{spec['mag']}.npy"
            np.save(out / fname, arr)  # (C, T) matching batch_speaker_first_stack.py
            rows.append(
                {
                    "output_npy": fname,
                    "dyad_id": spec["dyad_id"],
                    "speaker_id": spk,
                    "listener_id": lst,
                    "pair_id": f"{spk}_{lst}",
                    "speaker_aq": 2,
                    "listener_aq": 2 + spec["abs_daq"],
                    "abs_daq": spec["abs_daq"],
                    "aq_magnitude": spec["mag"],
                    "aq_mag_label": "High" if spec["mag"] else "Low",
                    "n_channels": n_channels,
                    "n_times": n_times,
                    "sfreq": sfreq,
                    "duration_sec": n_times / sfreq,
                    "flagged": str(spec["flagged"]),
                    "notes": "synthetic",
                }
            )

    manifest_path = out / "fullband250_manifest.csv"
    with open(manifest_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=manifest_cols)
        w.writeheader()
        w.writerows(rows)

    return out, manifest_path


def write_synthetic_state_edf_dataset(
    root_dir: str | Path,
    n_dyads: int = 3,
    n_channels: int = 8,
    n_times: int = 500,
    sfreq: float = 250.0,
    include_alphanumeric_dyad18: bool = True,
    include_faulty_dyad38: bool = True,
    include_mixed_rate_file: bool = False,
    seed: int = 7,
) -> tuple[Path, Path]:
    """Write synthetic per-participant speak/listen/rest EDF files + gender JSON.

    Requires ``mne`` (and ``edfio`` for EDF export).
    """
    import mne

    mne.set_log_level("ERROR")
    out = Path(root_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(int(seed))

    states = ("speak", "listen", "rest")
    state_axes = rng.randn(len(states), n_channels)
    state_axes /= np.linalg.norm(state_axes, axis=1, keepdims=True) + 1e-12

    ch_names = [f"E{i + 1}" for i in range(n_channels)] + ["VREF"]
    ch_types = ["eeg"] * (n_channels + 1)

    participant_gender: dict[str, str] = {}
    dyad_pairs: list[tuple[str, str, str]] = []
    for idx in range(n_dyads):
        if include_alphanumeric_dyad18 and idx == 0:
            dyad_pairs.append(("18", "59a", "59b"))
        else:
            dyad_pairs.append((str(20 + idx), str(60 + 2 * idx), str(61 + 2 * idx)))
    if include_faulty_dyad38:
        dyad_pairs.append(("38", "98", "99"))

    def _export(data_eeg: np.ndarray, file_sfreq: float, dest: Path) -> None:
        vref = np.zeros((1, data_eeg.shape[1]), dtype=np.float64)
        full = np.vstack([data_eeg.astype(np.float64) * 1e-5, vref])
        info = mne.create_info(ch_names=ch_names, sfreq=file_sfreq, ch_types=ch_types)
        raw = mne.io.RawArray(full, info, verbose="ERROR")
        raw.export(str(dest), fmt="edf", physical_range="auto", overwrite=True, verbose="ERROR")

    for d_idx, (dyad_id, p1, p2) in enumerate(dyad_pairs):
        for p_offset, pid in enumerate((p1, p2)):
            participant_gender[pid] = "F" if (d_idx + p_offset) % 2 == 0 else "M"
            for st_idx, st in enumerate(states):
                sig = generate_synthetic_eeg(
                    n_times=n_times,
                    n_channels=n_channels,
                    sfreq=sfreq,
                    seed=seed * 500 + d_idx * 20 + p_offset * 5 + st_idx,
                    class_vector=state_axes[st_idx] * 2.5,
                )
                file_sf = 1000.0 if (include_mixed_rate_file and d_idx == 1 and p_offset == 0 and st_idx == 0) else sfreq
                dest = out / f"fullband250_dyad{dyad_id}_{pid}_{st}.edf"
                _export(sig, file_sf, dest)

    # Also drop one unmatched EDF file to verify explicit logging / non-crash
    _export(
        np.zeros((n_channels, n_times), dtype=np.float32),
        sfreq,
        out / "unrecognized_notes_file.edf",
    )

    gender_json = out / "gender_metadata_audit.json"
    with open(gender_json, "w", encoding="utf-8") as fh:
        json.dump({"participant_gender": participant_gender}, fh, indent=2)

    return out, gender_json
