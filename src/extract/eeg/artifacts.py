"""EEG Artifact Removal Module."""

import contextlib
import io

import mne
import numpy as np
from asrpy.asr import ASR, asr_calibrate, asr_process, clean_windows
from mne.preprocessing import ICA

ASR_STEP: int = 32  # samples between ASR updates (asrpy default)
ASR_MIN_CALIBRATION_S: int = 30


def detect_bad_channels(raw: mne.io.BaseRaw) -> tuple[mne.io.BaseRaw, dict[str, list[str]]]:
    """Detect and mark bad EEG channels using flatline, correlation, and line-noise criteria.

    Args:
        raw: Raw EEG data.

    Returns:
        Tuple of (raw with bad channels marked in ``raw.info['bads']``,
        dict mapping criterion name to the list of channels it flagged).
    """
    if raw.info["bads"] is None:
        raw.info["bads"] = []

    # Flatline: channels with near-zero variance
    flatline_channels: list[str] = []
    flatline_threshold: float = 1e-6

    for ch in raw.ch_names:
        if ch not in raw.info["bads"]:
            ch_data = raw.get_data(picks=[ch])[0]
            if np.std(ch_data) < flatline_threshold:
                flatline_channels.append(ch)

    # Correlation: channels whose signal is dominated by a single neighbour
    correlation_channels: list[str] = []
    correlation_threshold: float = 0.8

    eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False)
    eeg_channels: list[str] = [raw.ch_names[i] for i in eeg_picks]

    if len(eeg_channels) > 1:
        eeg_data = raw.get_data(picks=eeg_picks)
        corr_matrix: np.ndarray = np.atleast_2d(np.corrcoef(eeg_data))
        for i in range(len(eeg_channels)):
            for j in range(i + 1, len(eeg_channels)):
                if abs(corr_matrix[i, j]) > correlation_threshold:
                    candidate: str = eeg_channels[j]
                    if candidate not in raw.info["bads"] + flatline_channels:
                        correlation_channels.append(candidate)

    # Line noise: channels with anomalously high 50 Hz power
    line_noise_channels: list[str] = []
    line_noise_threshold: float = 5.0

    eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False)
    if len(eeg_picks) > 0:
        spectrum = raw.compute_psd(method="welch", fmin=45, fmax=55, tmax=60, picks=eeg_picks, verbose=False)
        psd, freqs = spectrum.get_data(return_freqs=True)
        freq_50_idx: int = int(np.argmin(np.abs(freqs - 50)))
        power_50hz = psd[:, freq_50_idx]
        z_scores = (power_50hz - np.mean(power_50hz)) / np.std(power_50hz)
        for i, ch_idx in enumerate(eeg_picks):
            if z_scores[i] > line_noise_threshold:
                ch_name: str = raw.ch_names[ch_idx]
                already_bad: list[str] = raw.info["bads"] + flatline_channels + correlation_channels
                if ch_name not in already_bad:
                    line_noise_channels.append(ch_name)

    all_bad: list[str] = list(set(flatline_channels + correlation_channels + line_noise_channels))
    raw.info["bads"].extend(all_bad)

    rejected_info: dict[str, list[str]] = {
        "flatline": flatline_channels,
        "correlation": correlation_channels,
        "line_noise": line_noise_channels,
        "all": all_bad,
    }
    return raw, rejected_info


def _asr_process_chunked(data: np.ndarray, asr: ASR, mixing: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Reconstruct bursts chunk by chunk, so long recordings fit in memory.

    asrpy's own ``mem_splits`` skips the last update of every split and leaves up
    to 64 samples there uncleaned. Overlapping chunks that start on the update
    grid avoid this and give the same result as one pass over the whole recording.

    Args:
        data: High-passed data, shape (n_channels, n_samples).
        asr: ASR object holding the settings and the spectral weighting filter.
        mixing: Mixing matrix from ``asr_calibrate``.
        threshold: Threshold matrix from ``asr_calibrate``.

    Returns:
        Reconstructed data with the same shape as ``data``.
    """
    n_samples: int = data.shape[1]
    core: int = 250 * ASR_STEP
    margin: int = max(1, round(2 * asr.sfreq / ASR_STEP)) * ASR_STEP  # about 2 s, longer than the filter memory
    lookahead_s: float = asr.win_len / 2
    delay: int = int(round(lookahead_s * asr.sfreq))
    padded: np.ndarray = np.pad(data, ((0, 0), (0, margin + delay)))
    out: np.ndarray = np.empty_like(data)

    for start in range(0, n_samples, core):
        stop: int = min(start + core, n_samples)
        first: int = max(0, start - margin)
        cleaned: np.ndarray = np.asarray(
            asr_process(
                padded[:, first : stop + margin + delay],
                asr.sfreq,
                mixing,
                threshold,
                windowlen=asr.win_len,
                lookahead=lookahead_s,
                stepsize=ASR_STEP,
                ab=(asr.A, asr.B),
                mem_splits=1,
            )
        )
        out[:, start:stop] = cleaned[:, start - first + delay : stop - first + delay]
    return out


def apply_asr(raw: mne.io.BaseRaw, cutoff: float = 20.0, hp_freq: float = 1.0) -> mne.io.BaseRaw:
    """Remove burst artefacts in place with Artifact Subspace Reconstruction.

    Calibrates only on data outside BAD annotations. ASR expects high-passed
    data, so it runs on a high-passed copy and only the burst activity it finds
    there is subtracted from ``raw``. Slow activity below ``hp_freq`` is kept.

    Args:
        raw: Preloaded raw EEG data with BAD annotations already set for
             non-experimental periods. Channels marked bad are left unchanged.
        cutoff: ASR cutoff in standard deviations. Lower values are more
                aggressive; 20 to 30 is the commonly recommended range.
        hp_freq: High-pass cut-off in Hz of the copy that ASR works on.

    Returns:
        The same raw object with burst artefacts removed.

    Raises:
        ValueError: If less than 30 s of data is available for calibration.
    """
    sfreq: float = raw.info["sfreq"]
    picks: np.ndarray = mne.pick_types(raw.info, eeg=True, exclude="bads")
    highpassed: mne.io.BaseRaw = raw.copy().pick(picks)
    highpassed.filter(hp_freq, None, verbose=False)
    # asrpy ignores annotations, so leave the BAD segments out here
    calibration: np.ndarray = np.asarray(highpassed.get_data(reject_by_annotation="omit"))
    if calibration.shape[1] < ASR_MIN_CALIBRATION_S * sfreq:
        raise ValueError(f"ASR needs at least {ASR_MIN_CALIBRATION_S} s of data outside BAD annotations")

    asr: ASR = ASR(sfreq=sfreq, cutoff=cutoff)  # pyright: ignore[reportArgumentType]  # asrpy infers int from its default
    # asrpy prints a misleading "use cleaner data" hint when every window is clean
    with contextlib.redirect_stdout(io.StringIO()):
        clean: np.ndarray = clean_windows(
            calibration, sfreq, max_bad_chans=asr.max_bad_chans, win_len=asr.win_len, win_overlap=asr.win_overlap
        )[0]

    calibrated: tuple[np.ndarray, np.ndarray] = asr_calibrate(clean, sfreq, cutoff=cutoff, ab=(asr.A, asr.B))  # pyright: ignore[reportArgumentType, reportAssignmentType]  # asrpy infers int; SciPy sqrtm stub
    mixing: np.ndarray = np.asarray(calibrated[0])
    threshold: np.ndarray = np.asarray(calibrated[1])

    data: np.ndarray = np.asarray(highpassed.get_data())
    burst: np.ndarray = data - _asr_process_chunked(data, asr, mixing, threshold)
    raw.apply_function(lambda x: x - burst, picks=picks, channel_wise=False, verbose=False)
    return raw


def apply_line_noise_removal(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Remove 50 Hz line noise and harmonics via spectrum_fit notch filtering.

    Args:
        raw: Raw EEG data.

    Returns:
        Raw data with 50, 100, and 150 Hz components removed.
    """
    raw.notch_filter(freqs=[50, 100, 150], method="spectrum_fit", notch_widths=2, verbose=False)
    return raw


def ica_pipeline(raw: mne.io.BaseRaw, n_components: int = 20) -> ICA:
    """Run ICA decomposition and automatically flag EOG and ECG artefact components.

    Args:
        raw: Raw EEG data.
        n_components: Number of ICA components to compute.

    Returns:
        Fitted ICA object with artefact components flagged in ``ica.exclude``.
    """
    ica: ICA = ICA(
        n_components=n_components,
        random_state=97,
        method="picard",
        max_iter="auto",
        verbose=False,
    )
    eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False)
    ica.fit(raw, picks=eeg_picks)

    try:
        if len(mne.pick_types(raw.info, eog=True)) > 0:
            ica.find_bads_eog(raw, verbose=False)
        if len(mne.pick_types(raw.info, ecg=True)) > 0:
            ica.find_bads_ecg(raw, verbose=False)
    except Exception as e:
        print(f"Automatic artefact detection failed: {e}")

    return ica


def apply_ica_rejection(raw: mne.io.BaseRaw, ica: ICA, bad_components: list[int]) -> mne.io.BaseRaw:
    """Remove flagged ICA components from continuous data.

    Args:
        raw: Raw EEG data.
        ica: Fitted ICA object.
        bad_components: Component indices to exclude.

    Returns:
        Raw data with artefact components projected out.
    """
    if bad_components:
        ica.exclude = bad_components
        raw = ica.apply(raw)
    return raw
