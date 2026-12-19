"""Baseline-referenced SNR of the all-trial evoked response (Figure 7)."""

import mne
import numpy as np
import pandas as pd


def evoked_snr(data, times_ms, intervals):
    """Return per-channel baseline SD, RMS and SNR in dB. Endpoints are inclusive."""
    baseline = (times_ms >= -100) & (times_ms <= 0)
    sd = data[:, baseline].std(axis=1, ddof=0)
    rms = np.stack(
        [
            np.sqrt(
                np.mean(data[:, (times_ms >= start) & (times_ms <= end)] ** 2, axis=1)
            )
            for start, end in intervals
        ]
    )
    if not (
        np.isfinite(sd).all()
        and np.isfinite(rms).all()
        and (sd > 0).all()
        and (rms > 0).all()
    ):
        raise ValueError(
            "Evoked SNR requires nonzero finite baseline SD and response RMS."
        )
    return sd, rms, 20 * np.log10(rms / sd)


def score_participant(epochs, subject, modality, intervals, work):
    """Average all video-onset trials, then score the saved MNE evoked.

    The paper uses the precision and channel calibrations of the intermediate
    evoked FIF. Keep this round trip independent of any pre-existing files.
    """
    path = work / f"{subject}_{modality}-ave.fif"
    evoked = epochs.average(picks=epochs.ch_names)
    mne.write_evokeds(path, evoked, verbose="ERROR")
    evoked = mne.read_evokeds(
        path, condition=0, baseline=None, proj=False, verbose="ERROR"
    )
    times_ms = np.rint(evoked.times * 1000).astype(int)
    sd, rms, db = evoked_snr(evoked.data, times_ms, intervals)
    values = pd.DataFrame(
        {
            "participant": subject,
            "subject": int(subject[4:]),
            "modality": modality.upper(),
            "sensor": [name.split("-", 1)[0] for name in epochs.ch_names],
            "fif_channel": epochs.ch_names,
            "n_trials": evoked.nave,
            "response_rms_z": rms[-1],
            "baseline_sd_z": sd,
            "snr_ratio": rms[-1] / sd,
            "snr_db": db[-1],
        }
    )
    windows = [
        values[["modality", "sensor"]].assign(window_id=i, snr_db=score)
        for i, score in enumerate(db, start=1)
    ]
    return values, windows
