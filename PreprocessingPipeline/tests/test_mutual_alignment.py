"""Tests for aligning the two recordings after EEGLAB rejected different parts.

EEGLAB drops the rejected samples from the file it writes, so a boundary
annotation marks the join and its duration is the length that was removed.
``mutually_align_cuts`` has to put that time back before it compares the two
recordings; otherwise everything after a cut is shifted in time.
"""

import importlib.util
from pathlib import Path

import mne
import numpy as np
import pytest

# ``preprocessing/__init__.py`` imports the whole preprocessing stack (pyprep,
# mne-icalabel, ...), so load the module on its own to keep the test's
# requirements to mne and numpy.
_MODULE_PATH = Path(__file__).resolve().parents[1] / "preprocessing" / "mutual_alignment.py"
_spec = importlib.util.spec_from_file_location("mutual_alignment", _MODULE_PATH)
mutual_alignment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mutual_alignment)
mutually_align_cuts = mutual_alignment.mutually_align_cuts

SFREQ = 250
DURATION_S = 300


def _clock() -> np.ndarray:
    """The true time of every sample, in seconds."""
    return np.arange(DURATION_S * SFREQ) / SFREQ + 1.0


def _after_rejection(start_s: float, length_s: float) -> mne.io.Raw:
    """A recording as EEGLAB writes it after removing ``length_s`` at ``start_s``."""
    first = int(start_s * SFREQ)
    count = int(length_s * SFREQ)
    data = np.delete(_clock(), slice(first, first + count))[None]
    raw = mne.io.RawArray(data, mne.create_info(["E1"], SFREQ, "eeg"), verbose="ERROR")
    raw.set_annotations(mne.Annotations([first / SFREQ], [length_s], ["boundary"]))
    return raw


@pytest.fixture(autouse=True)
def _quiet_mne():
    mne.set_log_level("ERROR")


def test_recordings_stay_in_sync_after_different_cuts():
    """A 5 s cut in one recording and a 10 s cut in the other stay aligned."""
    one = _after_rejection(60, 5)
    two = _after_rejection(120, 10)

    clean_one, clean_two = mutually_align_cuts(one, two)

    first = clean_one.get_data()[0]
    second = clean_two.get_data()[0]
    assert len(first) == len(second) == (DURATION_S - 15) * SFREQ

    kept = (first != 0) & (second != 0)
    assert kept.sum() == (DURATION_S - 15) * SFREQ
    assert np.allclose(first[kept], second[kept]), (
        "the recordings are out of sync by up to "
        f"{np.abs(first[kept] - second[kept]).max():.3f} s of true time"
    )


def test_rejected_time_is_inserted_not_overwritten():
    """The samples after a cut keep their own time instead of being erased."""
    raw = _after_rejection(60, 5)

    clean, _ = mutually_align_cuts(raw, _after_rejection(60, 5))

    data = clean.get_data()[0]
    kept = data != 0
    assert kept.sum() == (DURATION_S - 5) * SFREQ
    # The surviving samples are the recorded clock values outside the rejected
    # window: nothing after the cut was overwritten and nothing is shifted.
    expected = np.concatenate([_clock()[: 60 * SFREQ], _clock()[65 * SFREQ:]])
    assert np.allclose(data[kept], expected)


def test_recordings_without_cuts_are_unchanged():
    raw_one = mne.io.RawArray(_clock()[None], mne.create_info(["E1"], SFREQ, "eeg"), verbose="ERROR")
    raw_two = mne.io.RawArray(_clock()[None], mne.create_info(["E1"], SFREQ, "eeg"), verbose="ERROR")

    clean_one, clean_two = mutually_align_cuts(raw_one, raw_two)

    assert np.allclose(clean_one.get_data()[0], _clock())
    assert np.allclose(clean_two.get_data()[0], _clock())
