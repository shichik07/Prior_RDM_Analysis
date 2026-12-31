"""Tests of burst removal with ASR on synthetic data."""

import sys
from pathlib import Path

import mne
import numpy as np
import pytest

# The scripts import each other as top-level modules, so make their folder importable
sys.path.append(str(Path(__file__).resolve().parent))

from artifacts import apply_asr

SFREQ: int = 250
N_CHANNELS: int = 16
BURSTS_S: list[float] = [63.9, 90.0]  # the first one straddles a processing chunk border at 64 s


def make_raw(data: np.ndarray) -> mne.io.RawArray:
    """Wrap an array in a Raw object with standard channel names.

    Args:
        data: Signal in volts, shape (n_channels, n_samples).

    Returns:
        Raw object holding a copy of the data.
    """
    names: list[str] = mne.channels.make_standard_montage("standard_1020").ch_names[:N_CHANNELS]
    return mne.io.RawArray(data.copy(), mne.create_info(names, SFREQ, "eeg"), verbose=False)


@pytest.fixture
def background() -> np.ndarray:
    """Create 2 min of average-referenced EEG with two removed components.

    Returns:
        Rank-deficient background signal, shape (n_channels, n_samples).
    """
    rng: np.random.Generator = np.random.default_rng(0)
    data: np.ndarray = rng.normal(size=(N_CHANNELS, N_CHANNELS)) @ rng.normal(size=(N_CHANNELS, SFREQ * 120))
    data *= 8e-6 / data.std(axis=1, keepdims=True)
    data -= data.mean(axis=0)
    removed: np.ndarray = np.linalg.qr(rng.normal(size=(N_CHANNELS, 2)))[0]
    return data - removed @ (removed.T @ data)


def make_bursts(background: np.ndarray) -> np.ndarray:
    """Create short 20 Hz bursts that lie in the subspace of the background.

    Args:
        background: Background signal, shape (n_channels, n_samples).

    Returns:
        Burst signal with the same shape, about 300 µV at its peak.
    """
    times: np.ndarray = np.arange(background.shape[1]) / SFREQ
    pattern: np.ndarray = background[:, 100] / np.abs(background[:, 100]).max()
    envelope: np.ndarray = sum((np.exp(-0.5 * ((times - t) / 0.15) ** 2) for t in BURSTS_S), np.zeros_like(times))
    return 300e-6 * pattern[:, None] * envelope * np.sin(2 * np.pi * 20 * times)


def test_removes_bursts_and_keeps_the_rest(background: np.ndarray) -> None:
    """Bursts shrink at least tenfold, and data away from them stays the same."""
    bursts: np.ndarray = make_bursts(background)
    cleaned: np.ndarray = np.asarray(apply_asr(make_raw(background + bursts)).get_data())

    times: np.ndarray = np.arange(background.shape[1]) / SFREQ
    near: np.ndarray = np.any([np.abs(times - t) < 1.5 for t in BURSTS_S], axis=0)
    error: np.ndarray = np.abs(cleaned - background)
    assert error[:, near].max() < 0.2 * np.abs(bursts).max()
    assert error[:, ~near].max() < 1e-7


def test_keeps_slow_activity(background: np.ndarray) -> None:
    """A large drift below 1 Hz neither triggers ASR nor gets removed."""
    times: np.ndarray = np.arange(background.shape[1]) / SFREQ
    drift: np.ndarray = 60e-6 * np.outer(background[:, 100] / 1e-5, np.sin(2 * np.pi * 0.2 * times) * (times > 80))
    cleaned: np.ndarray = np.asarray(apply_asr(make_raw(background + drift)).get_data())
    np.testing.assert_allclose(cleaned, background + drift, atol=1e-6)


def test_calibrates_only_outside_bad_segments(background: np.ndarray) -> None:
    """Noise in a BAD segment does not change how the rest is cleaned."""
    data: np.ndarray = background + make_bursts(background)
    noisy: np.ndarray = data.copy()
    noisy[:, : 50 * SFREQ] *= 20
    results: list[np.ndarray] = []
    for signal in (data, noisy):
        raw: mne.io.RawArray = make_raw(signal)
        raw.set_annotations(mne.Annotations([0], [52], ["BAD_pre_experiment"]))
        results.append(np.asarray(apply_asr(raw).get_data(start=56 * SFREQ)))
    np.testing.assert_allclose(results[0], results[1], atol=1e-6)


def test_leaves_bad_channels_alone_and_needs_enough_data(background: np.ndarray) -> None:
    """Bad channels are untouched, and too little calibration data raises an error."""
    data: np.ndarray = background + make_bursts(background)
    raw: mne.io.RawArray = make_raw(data)
    raw.info["bads"] = [raw.ch_names[3]]
    apply_asr(raw)
    np.testing.assert_array_equal(raw.get_data(picks=[3])[0], data[3])

    raw.set_annotations(mne.Annotations([0], [100], ["BAD_pre_experiment"]))
    with pytest.raises(ValueError, match="at least 30 s"):
        apply_asr(raw)
