"""Source and layout code for the eight HAD-MEEG paper figures."""

from src.config import RESOURCES_ROOT

FIGURE_RESOURCES = RESOURCES_ROOT / "paper_figures"
QUALITY_FIGURES = {"fig6", "fig7"}
FIG4_EXAMPLE = ("01", "01")


def example_recordings(config):
    """Return the raw and preprocessed paths for each modality in a Fig. 4 example."""
    subject, run = FIG4_EXAMPLE
    for modality in ("meg", "eeg"):
        bids = config.raw_path(
            subject=subject, session=modality, task="action", run=run, datatype=modality
        )
        yield bids, config.preprocessed_path(bids)


def meg_ica_inputs(meg, preprocessed):
    """Use the MEG derivatives from the same run and directory as the clean traces."""
    prefix = meg.basename
    return (
        preprocessed.with_name(f"{prefix}_desc-ica_meg.fif"),
        preprocessed.with_name(f"{prefix}_desc-ica_meg.tsv"),
        preprocessed.with_name(f"{prefix}_desc-badchs_meg.tsv"),
    )
