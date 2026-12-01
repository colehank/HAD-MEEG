"""Source and layout code for the seven HAD-MEEG paper figures."""

from src.config import RESOURCES_ROOT

FIGURE_RESOURCES = RESOURCES_ROOT / "paper_figures"
PSD_EXAMPLE = ("01", "01")
ICA_EXAMPLE = ("02", "02")


def example_recordings(config, example):
    """Return the raw and preprocessed paths for each modality in a Fig. 4 example."""
    subject, run = example
    for modality in ("meg", "eeg"):
        bids = config.raw_path(
            subject=subject, session=modality, task="action", run=run, datatype=modality
        )
        yield bids, config.preprocessed_path(bids)
