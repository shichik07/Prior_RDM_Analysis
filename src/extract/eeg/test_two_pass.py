"""End-to-end test of the two-pass ICA pipeline on synthetic BrainVision recordings.

Drives the same command lines a user types, for one subject (run_pipeline.py)
and for a batch (run_all.py). No real data or external drive is needed.
"""

import json
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

# The scripts import each other as top-level modules, so make their folder importable
sys.path.append(str(Path(__file__).resolve().parent))

import run_all
import run_pipeline

SFREQ: int = 500
TRIAL_S: float = 3.0
RESPONSE_DELAY_S: float = 0.8
FLAT_CHANNEL: str = "T8"
EEG_CHANNELS: list[str] = [
    *("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4", "T8"),
    *("CP5", "CP1", "CPz", "CP2", "CP6", "P7", "P3", "P1", "Pz", "P2", "P4", "P8", "POz", "O1", "O2"),
]
FRONTAL_GAIN: dict[str, float] = {"Fp1": 1.0, "Fp2": 1.0, "F7": 0.5, "F3": 0.5, "Fz": 0.5, "F4": 0.5, "F8": 0.5}
BURST_TRIALS: list[int] = [9, 22]
BURST_GAIN: dict[str, float] = {"T7": 1.0, "C3": 0.6, "CP5": 0.6, "FC5": 0.5, "P7": 0.4}
ONSET_CODES: list[int] = run_pipeline.ONSET_CODES * 2


def write_recording(eeg_dir: Path, subject_id: str, seed: int) -> None:
    """Write a synthetic BrainVision recording with blinks, two bursts and one flat channel.

    The header names a generic data file, like the real recordings whose
    internal filenames do not match the files on disk.

    Args:
        eeg_dir: Directory that holds one folder per subject.
        subject_id: Subject folder and file name.
        seed: Random seed for the synthetic signal.
    """
    rng: np.random.Generator = np.random.default_rng(seed)
    channels: list[str] = [*EEG_CHANNELS, "HEOG", "VEOG"]
    first_onset_s: float = 8.0
    n_samples: int = int((first_onset_s + TRIAL_S * len(ONSET_CODES) + 8.0) * SFREQ)
    times: np.ndarray = np.arange(n_samples) / SFREQ

    # Mixed non-Gaussian sources, scaled to about 5 µV per channel
    sources: np.ndarray = rng.laplace(size=(len(EEG_CHANNELS), n_samples))
    eeg: np.ndarray = rng.normal(size=(len(EEG_CHANNELS), len(EEG_CHANNELS))) @ sources
    eeg *= 5.0 / eeg.std(axis=1, keepdims=True)

    # A 150 µV blink every 4 s, strongest over the forehead and in VEOG
    blink: np.ndarray = 150.0 * np.exp(-0.5 * (((times % 4.0) - 2.0) / 0.08) ** 2)
    gains: np.ndarray = np.array([FRONTAL_GAIN.get(ch, 0.05) for ch in EEG_CHANNELS])
    eeg += gains[:, None] * blink
    # A 250 µV muscle-like burst during two trials, strongest over the left temporal lobe
    burst: np.ndarray = np.zeros(n_samples)
    for trial in BURST_TRIALS:
        centre_s: float = first_onset_s + trial * TRIAL_S + 0.4
        burst += 250.0 * np.exp(-0.5 * ((times - centre_s) / 0.1) ** 2) * np.sin(2 * np.pi * 30 * times)
    eeg += np.array([BURST_GAIN.get(ch, 0.0) for ch in EEG_CHANNELS])[:, None] * burst
    eeg[EEG_CHANNELS.index(FLAT_CHANNEL)] = 0.0
    heog: np.ndarray = rng.normal(scale=5.0, size=n_samples)
    veog: np.ndarray = blink + rng.normal(scale=5.0, size=n_samples)
    data: np.ndarray = np.vstack([eeg, heog, veog])

    markers: list[tuple[int, float]] = [(1, first_onset_s - 2.0)]
    for i, code in enumerate(ONSET_CODES):
        onset_s: float = first_onset_s + i * TRIAL_S
        response: int = code + (100 if i % 4 else 104)  # every fourth response is incorrect
        markers += [(code, onset_s), (response, onset_s + RESPONSE_DELAY_S)]
    markers.append((11, first_onset_s + TRIAL_S * len(ONSET_CODES)))

    folder: Path = eeg_dir / subject_id
    folder.mkdir(parents=True)
    stem: str = f"RDM_HC_participant_{subject_id}"
    (data.T / 0.1).astype("<i2").tofile(folder / f"{stem}.eeg")
    channel_lines: str = "\n".join(f"Ch{i}={ch},,0.1,µV" for i, ch in enumerate(channels, 1))
    (folder / f"{stem}.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n\n"
        "[Common Infos]\nCodepage=UTF-8\nDataFile=generic.eeg\nMarkerFile=generic.vmrk\n"
        "DataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        f"NumberOfChannels={len(channels)}\nSamplingInterval={1_000_000 // SFREQ}\n\n"
        f"[Binary Infos]\nBinaryFormat=INT_16\n\n[Channel Infos]\n{channel_lines}\n",
        encoding="utf-8",
    )
    marker_lines: str = "\n".join(
        f"Mk{i}=Stimulus,S{code:3d},{round(t * SFREQ) + 1},1,0" for i, (code, t) in enumerate(markers, 2)
    )
    (folder / f"{stem}.vmrk").write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n\n"
        "[Common Infos]\nCodepage=UTF-8\nDataFile=generic.eeg\n\n"
        f"[Marker Infos]\nMk1=New Segment,,1,1,0,20260101120000000000\n{marker_lines}\n",
        encoding="utf-8",
    )


@pytest.fixture
def pipeline_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Point both scripts at temporary input and output directories.

    Args:
        tmp_path: Temporary directory provided by pytest.
        monkeypatch: Fixture that restores the patched paths afterwards.

    Returns:
        Tuple of (raw EEG directory, output directory).
    """
    eeg_dir: Path = tmp_path / "raw"
    output_dir: Path = tmp_path / "processed"
    for module in (run_pipeline, run_all):
        monkeypatch.setattr(module, "EEG_DIR", eeg_dir)
        monkeypatch.setattr(module, "OUTPUT_DIR", output_dir)
    return eeg_dir, output_dir


def run_cli(monkeypatch: pytest.MonkeyPatch, script: str, *args: str) -> None:
    """Run one of the pipeline scripts with command-line arguments.

    Args:
        monkeypatch: Fixture used to replace sys.argv.
        script: "run_pipeline" or "run_all".
        *args: Command-line arguments.
    """
    monkeypatch.setattr(sys, "argv", [f"{script}.py", *args])
    if script == "run_pipeline":
        run_pipeline.main()
    else:
        run_all.main()


def check_and_approve_review(output_dir: Path, subject_id: str) -> None:
    """Check the Pass 1 outputs, then set the review flag as a human would.

    Args:
        output_dir: Pipeline output directory.
        subject_id: Subject identifier.
    """
    out: Path = output_dir / subject_id
    assert (out / f"{subject_id}_ica.fif").exists()
    assert (out / f"{subject_id}_ica_components.png").exists()
    assert (out / f"{subject_id}_ica_properties.pdf").exists()
    review_path: Path = out / f"{subject_id}_ica_review.json"
    review: dict[str, object] = json.loads(review_path.read_text())
    assert review["auto_exclude"], "the synthetic blinks should be auto-detected"
    assert review["confirmed_exclude"] == review["auto_exclude"]
    assert review["bad_channels"] == [FLAT_CHANNEL]
    assert review["reviewed"] is False
    review["reviewed"] = True
    review_path.write_text(json.dumps(review))


def check_final_outputs(output_dir: Path, subject_id: str) -> None:
    """Check that Pass 2 removed blinks and bursts and saved usable epochs.

    Args:
        output_dir: Pipeline output directory.
        subject_id: Subject identifier.
    """
    out: Path = output_dir / subject_id
    raw: mne.io.BaseRaw = mne.io.read_raw_fif(out / f"{subject_id}_preprocessed_raw.fif", preload=True)
    assert raw.info["sfreq"] == run_pipeline.SFREQ_TARGET
    assert raw.info["bads"] == []
    signals: np.ndarray = np.asarray(raw.get_data(picks=["Fp1", "VEOG"]))
    assert abs(np.corrcoef(signals)[0, 1]) < 0.3, "blinks should be gone from Fp1"

    for lock in ("stimulus", "response"):
        epochs: mne.BaseEpochs = mne.read_epochs(out / f"{subject_id}_epochs_{lock}.fif")
        assert len(epochs) == len(ONSET_CODES)
        metadata: pd.DataFrame = pd.read_csv(out / f"{subject_id}_epoch_metadata_{lock}.csv")
        assert metadata["condition"].value_counts().to_dict() == dict.fromkeys(run_pipeline.COND_MAP.values(), 8)
    assert (out / f"{subject_id}_cpp_qc.png").exists()
    log: str = (out / f"{subject_id}_processing_log.txt").read_text()
    n_without_asr: int = len(ONSET_CODES) - len(BURST_TRIALS)
    assert f"Epochs kept w/o ASR:    {n_without_asr} stimulus, {n_without_asr} response" in log


def test_single_subject(pipeline_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """Both passes run for one subject, and Pass 2 refuses to start before the review."""
    eeg_dir, output_dir = pipeline_dirs
    write_recording(eeg_dir, "SYN01", seed=1)

    run_cli(monkeypatch, "run_pipeline", "--subject", "SYN01", "--stage", "ica")
    with pytest.raises(RuntimeError, match="ICA review not completed"):
        run_cli(monkeypatch, "run_pipeline", "--subject", "SYN01", "--stage", "final")

    check_and_approve_review(output_dir, "SYN01")
    run_cli(monkeypatch, "run_pipeline", "--subject", "SYN01", "--stage", "final")
    check_final_outputs(output_dir, "SYN01")


def test_plots_stage_keeps_review(pipeline_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """--stage plots rebuilds the PDF and leaves the ICA and the edited review alone."""
    eeg_dir, output_dir = pipeline_dirs
    write_recording(eeg_dir, "SYN01", seed=1)
    with pytest.raises(FileNotFoundError, match="Run --stage ica first"):
        run_cli(monkeypatch, "run_pipeline", "--subject", "SYN01", "--stage", "plots")

    run_cli(monkeypatch, "run_pipeline", "--subject", "SYN01", "--stage", "ica")
    out: Path = output_dir / "SYN01"
    pdf_path: Path = out / "SYN01_ica_properties.pdf"
    pdf_path.unlink()
    check_files: list[Path] = [out / "SYN01_ica.fif", out / "SYN01_ica_review.json"]
    check_files[1].write_text('{"confirmed_exclude": [0, 3], "reviewed": true}')
    before: list[bytes] = [f.read_bytes() for f in check_files]

    run_cli(monkeypatch, "run_pipeline", "--subject", "SYN01", "--stage", "plots")
    assert pdf_path.read_bytes().startswith(b"%PDF")
    assert [f.read_bytes() for f in check_files] == before


def test_batch(
    pipeline_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both passes run for every subject found, and --skip-done skips finished ones."""
    eeg_dir, output_dir = pipeline_dirs
    subjects: list[str] = ["SYN01", "SYN02"]
    for seed, subject_id in enumerate(subjects, 1):
        write_recording(eeg_dir, subject_id, seed)

    run_cli(monkeypatch, "run_all", "--stage", "ica")
    for subject_id in subjects:
        check_and_approve_review(output_dir, subject_id)

    run_cli(monkeypatch, "run_all", "--stage", "final")
    for subject_id in subjects:
        check_final_outputs(output_dir, subject_id)

    for stage in ("ica", "final"):
        capsys.readouterr()
        run_cli(monkeypatch, "run_all", "--stage", stage, "--skip-done")
        assert "Skipped   : 2" in capsys.readouterr().out


def test_skip_done_retries_interrupted_ica_pass(pipeline_dirs: tuple[Path, Path]) -> None:
    """A Pass 1 that stopped before writing the review file does not count as done."""
    _, output_dir = pipeline_dirs
    out: Path = output_dir / "SYN01"
    out.mkdir(parents=True)
    (out / "SYN01_ica.fif").touch()
    assert not run_all.already_processed("SYN01", "ica")

    (out / "SYN01_ica_review.json").touch()
    assert run_all.already_processed("SYN01", "ica")
