# %%
from __future__ import annotations

from typing import Tuple
from src import Epocher, DataConfig, AnalyseConfig

cfg_data = DataConfig()
cfg_anal = AnalyseConfig()
# %%
# Runtime configuration
N_JOBS: int = cfg_anal.n_jobs
TMIN: float = -0.1  # epochs' start time
TMAX: float = 2.0  # epochs' end time
STIM_ID: str = "video on"  # event to epoch around
BASELINE: Tuple[float | None, float] = (None, 0.0)  # baseline correction period
BASELINE_MODE: str = "zscore"  # baseline correction mode
HIGHPASS: float = 0.1  # highpass filter cutoff
LOWPASS: float = 40.0  # lowpass filter cutoff
SFREQ: float = 250.0  # resampling frequency


if __name__ == "__main__":
    recordings = cfg_data.source_bids_list
    if not recordings:
        raise SystemExit("No MEG or EEG recordings found under MEEG_BIDS_ROOT.")
    missing = [
        str(path)
        for raw in recordings
        if not (path := cfg_data.preprocessed_path(raw)).is_file()
    ]
    missing.extend(
        str(cfg_data.derivatives_root / "detailed_events" / f"sub-{sub}_events.tsv")
        for sub in sorted(
            {raw.subject for raw in recordings} - cfg_data.detailed_events.keys()
        )
    )
    if missing:
        raise SystemExit("Missing epoching inputs:\n  " + "\n  ".join(missing))

    Epocher(cfg_data).run(
        n_jobs=N_JOBS,
        tmin=TMIN,
        tmax=TMAX,
        stimid=STIM_ID,
        baseline=BASELINE,
        baseline_mode=BASELINE_MODE,
        highpass=HIGHPASS,
        lowpass=LOWPASS,
        sfreq=SFREQ,
    )
