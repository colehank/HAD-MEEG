# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm

from src import DataConfig, PlotConfig
from src.viz.participant_quality import (
    add_modality_legend,
    make_panel_axes,
    plot_participant_violins,
    save_quality_panel,
    set_quality_ylabel,
    set_subject_ticks,
    single_modality_labels,
)


# === Paths & constants ===
cfg_plot = PlotConfig()

FONT_SIZE: int = 20
FONT_PATH = cfg_plot.font_path

COLOR_MEG = cfg_plot.colors["meg"]
COLOR_EEG = cfg_plot.colors["eeg"]
fm.fontManager.addfont(FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=FONT_PATH).get_name()
# %%


def get_files(root_dir: Path) -> dict[str, Path]:
    """Prefer the released event TSV when a legacy CSV exists for the same subject."""
    files = {}
    for pattern in ("sub-*.csv", "sub-*_events.tsv"):
        for path in sorted(root_dir.glob(pattern)):
            subject = path.stem.split("_")[0].removeprefix("sub-")
            files[subject] = path
    return files


def extract_sub_accuracy(file_path: Path) -> list[dict[str, object]]:
    """Compute each run's proportion correct across stimulus trials."""
    events = pd.read_csv(file_path, sep="\t" if file_path.suffix == ".tsv" else ",")
    if "event_name" in events:
        events = events.loc[events["event_name"] == "video_on"].copy()
    # CSV and TSV exports encode the same response flags as booleans or as 0/1.
    flags = events["resp_is_right"].astype("string").str.strip().str.lower()
    responses = flags.map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    if responses.isna().any():
        raise ValueError(
            f"Missing or invalid resp_is_right on a stimulus trial in {file_path}"
        )
    events["accuracy"] = responses
    accuracy = events.groupby(["session", "run"], as_index=False)["accuracy"].mean()
    accuracy["sub"] = file_path.stem.split("_")[0].removeprefix("sub-")
    return accuracy[["sub", "session", "run", "accuracy"]].to_dict("records")


def extract_accuracy(files_dict: dict[str, Path]) -> pd.DataFrame:
    if not files_dict:
        raise FileNotFoundError("No detailed event TSVs or CSVs found")
    return pd.DataFrame(
        record for path in files_dict.values() for record in extract_sub_accuracy(path)
    )


def plot_accuracy_violin_box(
    df: pd.DataFrame,
    color_meg: str | tuple = COLOR_MEG,
    color_eeg: str | tuple = COLOR_EEG,
    *,
    modality_labels=None,
    panel=None,
    sharex=None,
    show_xlabel=True,
) -> plt.Figure:
    """
    Plot subject recognition accuracy (MEG/EEG) as split violin + boxplot.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: 'sub', 'modality', 'acc'.
    color_meg : color-like
        Color for MEG violins.
    color_eeg : color-like
        Color for EEG violins.
    modality_labels : dict of int to str, optional
        M or E for participants with only MEG or EEG recordings.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.
    """
    fig, _, ax = make_panel_axes(panel=panel, sharex=sharex)

    plot_participant_violins(
        ax,
        df,
        x="sub",
        y="acc",
        palette={"MEG": color_meg, "EEG": color_eeg},
    )

    ax.set_ylim(0.55, 1.0)
    ax.set_yticks([0.6, 0.8, 1.0])
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    set_quality_ylabel(ax, "Accuracy")
    ax.tick_params(axis="x", labelsize=FONT_SIZE - 2)
    ax.tick_params(axis="y", labelsize=FONT_SIZE - 2)

    add_modality_legend(ax)

    if modality_labels is None:
        meg = set(df.loc[df["modality"] == "MEG", "sub"])
        eeg = set(df.loc[df["modality"] == "EEG", "sub"])
        modality_labels = single_modality_labels(meg, eeg)
    set_subject_ticks(ax, modality_labels=modality_labels, show_xlabel=show_xlabel)
    return fig


# %%
def accuracy_table(config):
    """One proportion correct per participant, modality and run."""
    files = get_files(config.derivatives_root / "detailed_events")
    acc = extract_accuracy({sub: files[sub] for sub in config.subjects if sub in files})
    df = acc.rename(columns={"session": "modality", "accuracy": "acc"})
    df["modality"] = df["modality"].str.strip().str.upper()
    df["sub"] = df["sub"].astype(int)
    df = df.loc[df["modality"].isin(["EEG", "MEG"]), ["sub", "modality", "acc", "run"]]
    return df.sort_values(["sub", "modality", "run"]).reset_index(drop=True)


def render_panel(config, *, table_path=None, **layout):
    """Render Figure 6a from the configured detailed events."""
    df = accuracy_table(config)
    if table_path is not None:
        df.to_csv(table_path, index=False)

    recordings = config.source_bids_list
    meg = {int(bp.subject) for bp in recordings if bp.datatype == "meg"}
    eeg = {int(bp.subject) for bp in recordings if bp.datatype == "eeg"}
    for modality in ["MEG", "EEG"]:
        mod_data = df[df["modality"] == modality]
        mean_acc = mod_data["acc"].mean()
        std_acc = mod_data["acc"].std()
        print(f"{modality} accuracy: {mean_acc * 100:.2f}% ± {std_acc * 100:.2f}%")

    all_acc = df["acc"]
    mean_acc = all_acc.mean()
    std_acc = all_acc.std()
    print(f"Overall accuracy: {mean_acc * 100:.2f}% ± {std_acc * 100:.2f}%")

    return plot_accuracy_violin_box(
        df, modality_labels=single_modality_labels(meg, eeg), **layout
    )


if __name__ == "__main__":
    config = DataConfig()
    out = config.results_root / "basic-accuracy"
    out.mkdir(parents=True, exist_ok=True)
    fig = render_panel(config, table_path=out / "accuracy.csv")
    save_quality_panel(fig, out / "accuracy")
    plt.close(fig)
