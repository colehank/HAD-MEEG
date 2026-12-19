"""Compute fusion time courses for the paper or the full set of sensor groups."""

import argparse

import numpy as np
from joblib import dump, load
from loguru import logger

from src import RESOURCES_ROOT, DataConfig
from src.config import AnalyseConfig
from src.evo import EvokedSet
from src.rsa import RSA, TimeRDM
from src.rsa.fusion import class_features, compute_figure_rsa
from src.utils import get_soi_picks

SOIS = ["O", "P", "C", "F", "T", "OT", "all"]  # (M/EEG) sensor of interests
ROIS = ["EV", "VS", "DS", "LS"]  # (fMRI) regions of interest
N_ITER = 1000  # number of iterations for bootstrap
ALPHA = 0.05  # significance level for confidence interval


# %%
def fusion(
    space_rdm: np.ndarray,
    time_rdms: np.ndarray,
    corr_method: str = "spearman",
    sig_method: str = "bootstrap",
    n_jobs: int = 1,
    n_iter: int = N_ITER,
    alpha: float = ALPHA,
    input_type: str = "one2n",
):
    rsa = RSA(
        rdm1=space_rdm,
        rdm2=time_rdms,
        input_type=input_type,
        n_jobs=n_jobs,
        n_iter=n_iter,
        alpha=alpha,
    )
    corr, sig = rsa.compute(
        corr_method=corr_method,
        sig_method=sig_method,
    )
    return corr, sig


# %%
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure-8",
        action="store_true",
        help="Compute only the full-sensor EVC and LVC analysis.",
    )
    args = parser.parse_args()
    cfg = DataConfig()
    jobs = AnalyseConfig().n_jobs
    evo_dir = cfg.results_root / "evos" / "grand_evo"
    save_dir = cfg.results_root / "rsa"
    mevo: EvokedSet = load(evo_dir / "grand_evo_meg.pkl")
    eevo: EvokedSet = load(evo_dir / "grand_evo_eeg.pkl")
    fmri_rdms = np.load(RESOURCES_ROOT / "fmri-rdms.npz")

    paper = compute_figure_rsa(
        {"meg": mevo, "eeg": eevo},
        fmri_rdms,
        save_dir / "figure8",
        workers=min(2, max(1, jobs)),
    )
    if args.figure_8:
        return
    classorder = fmri_rdms["order"]

    # Use the same −r matrices for every fMRI ROI and for MEG–EEG fusion.
    # The bundled fMRI RDMs are already expressed as −r.
    results = {roi: {} for roi in ROIS}
    for soi in SOIS:
        logger.info(f"Processing sensors: {soi}")
        meg_rdms = TimeRDM.compute(
            class_features(mevo, classorder, get_soi_picks(mevo[0], soi))
        )
        eeg_rdms = TimeRDM.compute(
            class_features(eevo, classorder, get_soi_picks(eevo[0], soi))
        )
        for roi in ROIS:
            if soi == "all" and roi in paper:
                results[roi][soi] = paper[roi]
                continue
            rdm = fmri_rdms[roi]
            meg_corr, meg_sig = fusion(rdm, meg_rdms, n_jobs=jobs)
            eeg_corr, eeg_sig = fusion(rdm, eeg_rdms, n_jobs=jobs)
            results[roi][soi] = {
                "meg_corr": meg_corr,
                "meg_sig": meg_sig,
                "eeg_corr": eeg_corr,
                "eeg_sig": eeg_sig,
            }
        if soi == "all":
            meg_eeg_corr, meg_eeg_sig = fusion(
                meg_rdms, eeg_rdms, input_type="n2n", n_jobs=jobs
            )
            results["MEG vs. EEG"] = {
                "meg_eeg_corr": meg_eeg_corr,
                "meg_eeg_sig": meg_eeg_sig,
            }
    dump(results, save_dir / "results.pkl")


if __name__ == "__main__":
    main()
