"""Synthetic job-list tests for the adapter CLI."""
import sys
from types import SimpleNamespace

import pytest

from Preprocessing250Hz import run_aperiodic_extractor_adapter as adapter


def cli_args(tmp_path, count, index):
    return [
        "adapter", "--source-script", str(tmp_path / "missing.py"),
        "--input-dir", str(tmp_path / "input"), "--out-dir", str(tmp_path / "out"),
        "--qc-dir", str(tmp_path / "qc"), "--shard-count", str(count),
        "--shard-index", str(index),
    ]


@pytest.mark.parametrize("count,index", [(0, 0), (-1, 0), (1, 1), (2, -1), (2, 2)])
def test_invalid_shard_rejected_before_processing(tmp_path, monkeypatch, capsys, count, index):
    monkeypatch.setattr(sys, "argv", cli_args(tmp_path, count, index))
    with pytest.raises(SystemExit) as error:
        adapter.main()
    assert error.value.code == 2
    assert "--shard-" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "qc").exists()


@pytest.mark.parametrize("count", [1, 3, 8])
def test_shards_are_disjoint_and_exhaustive(tmp_path, monkeypatch, capsys, count):
    source = tmp_path / "input"
    output = tmp_path / "out"
    source.mkdir()
    output.mkdir()
    names = {f"dyad_{i}_1_speak.edf" for i in range(1, 6)}
    for name in names:
        (source / name).touch()
        (output / name.replace("dyad_", "nonOsci_dyad")).touch()
    (source / "dyad_1_1_rest.edf").touch()
    (source / "unmatched.edf").touch()
    # Existing destination files let us inspect the actual selected jobs without
    # invoking the external collaborator's script or reading any private EEG.
    config = SimpleNamespace(**dict.fromkeys([
        "_SPECPARAM_PACKAGE", "FIT_RANGE", "APERIODIC_MODE", "PEAK_WIDTH_LIMITS",
        "MAX_N_PEAKS", "PEAK_THRESHOLD", "MIN_PEAK_HEIGHT",
        "WELCH_WINDOW_SEC", "WELCH_OVERLAP_FRAC",
    ], "synthetic"))
    monkeypatch.setattr(adapter, "load_source_module", lambda path: config)
    seen = set()
    for index in range(count):
        monkeypatch.setattr(sys, "argv", cli_args(tmp_path, count, index))
        adapter.main()
        selected = {line.split("] ")[1].split(" ->")[0]
                    for line in capsys.readouterr().out.splitlines()
                    if "-> exists, skip" in line}
        assert selected == set(sorted(names)[index::count])
        assert not seen.intersection(selected)
        seen.update(selected)
    assert seen == names
