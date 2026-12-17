"""Figure 4b. Show rejected MEG components and before/after M/EEG traces."""

from mne_bids import read_raw_bids
import mne
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle
from src import DataConfig, PlotConfig
from src.prep.ica import ICARunner
from src.prep.line_noise import LineNoiseRunner
from src.viz.paper_figures import example_recordings, meg_ica_inputs
from src.viz.utils import get_2d_pos

cfg_data = DataConfig()
cfg_plot = PlotConfig()
T_MIN = 275
T_MAX = 290
# Figure label, zero-based component index, and original annotation.
# The ocular labels reflect a visual interpretation specific to Figure 4b.
# Keep the published ICA annotations in the third column for validation.
COMPONENTS = (
    ("cardio", 17, "heart beat"),
    ("blink", 15, "eye movement"),
    ("saccade", 0, "eye blink"),
)
TOPOMAP_AXES_PT = 72
TOPOMAP_TRACE_GAP_PT = 8

ROOT = cfg_data.bids_root
SAVE_DIR = cfg_data.results_root / "prepshow-ica"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

FONT_PATH = cfg_plot.font_path
FONT_SIZE = cfg_plot.font_size
fm.fontManager.addfont(FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=FONT_PATH).get_name()


def load_ica_example(meg, preprocessed):
    """Recreate the input to the published ICA without fitting a new model."""
    model_path, labels_path, channels_path = meg_ica_inputs(meg, preprocessed)
    ica = mne.preprocessing.read_ica(model_path)
    labels = pd.read_csv(labels_path, sep="\t", index_col="component")
    excluded = labels.loc[labels.status == "bad", "ic_type"]
    if sorted(ica.exclude) != sorted(excluded.index):
        raise ValueError(f"ICA exclusions disagree with {labels_path}")
    for _, index, expected in COMPONENTS:
        if excluded.get(index) != expected:
            raise ValueError(
                f"Expected removed IC{index:02d} ({expected}) in {labels_path}"
            )

    # No MEG channel was interpolated in this example. Do not silently omit
    # interpolation if a different recording or preprocessing result is used.
    channels = pd.read_csv(channels_path, sep="\t")
    if channels.status_description.eq("fixed").any():
        raise ValueError(f"Unexpected interpolated channels in {channels_path}")
    raw = read_raw_bids(meg).pick(ica.ch_names).load_data()
    raw.filter(0.1, 100).resample(250)
    denoised = LineNoiseRunner(raw).run(save_deriv=False)
    denoised.apply_gradient_compensation(3)
    fit_input = ICARunner(denoised)._prep_raw(denoised, 1.0, 100.0, 250.0)
    if fit_input.ch_names != ica.ch_names or fit_input.n_times != ica.n_samples_:
        raise ValueError(f"MEG data do not match the saved ICA in {model_path}")
    return ica, fit_input


def example_traces(bids, preprocessed, picks):
    """Match the raw traces to the sampling rate and passband of the release."""
    clean = mne.io.read_raw_fif(preprocessed).pick(picks)
    raw = read_raw_bids(bids).pick(picks).load_data()
    raw.resample(clean.info["sfreq"]).filter(
        clean.info["highpass"], clean.info["lowpass"]
    )
    if raw.n_times != clean.n_times or raw.n_times < T_MAX * raw.info["sfreq"]:
        raise ValueError(f"Cannot match the requested interval for {bids.basename}")
    return extract_raw_data(raw), extract_raw_data(clean)


def extract_raw_data(raw):
    time_slice = slice(*raw.time_as_index((T_MIN, T_MAX)))
    data = raw.get_data()[:, time_slice]
    data = (data - data.mean(axis=1, keepdims=True)) / data.std(axis=1, keepdims=True)
    return data, raw.times[time_slice]


def make_main_plot(
    T_MIN,
    T_MAX,
    fontsize,
    ica,
    raw4plot,
    arti_data,
    colors,
    pre_data,
    pos_data,
    Epre_data,
    Epos_data,
    picks_ch,
    Epicks_ch,
):
    plt.close("all")
    gx, gy, fx, fy = 6, 12, 12, 3.5
    gs = GridSpec(gx, gy, wspace=1, hspace=2)
    fig = plt.figure(figsize=(fx, fy), dpi=600)

    # ICA sources
    ax4 = fig.add_subplot(gs[0:2, 2:5])
    ax5 = fig.add_subplot(gs[2:4, 2:5])
    ax6 = fig.add_subplot(gs[4:6, 2:5])
    # raw data
    ax7 = fig.add_subplot(gs[0:3, 5:])
    ax8 = fig.add_subplot(gs[3:6, 5:])

    # Use a physical diameter so the topomaps are sized independently of
    # the GridSpec gaps and remain centered on the corresponding traces.
    figure_width_pt = 72 * fx
    width = TOPOMAP_AXES_PT / figure_width_pt
    height = TOPOMAP_AXES_PT / (72 * fy)
    column = gs[0:2, 0:2].get_position(fig)
    center_x = (column.x0 + column.x1) / 2
    trace_left = center_x + width / 2 + TOPOMAP_TRACE_GAP_PT / figure_width_pt
    sensor_positions = get_2d_pos(raw4plot)
    head_radius = 0.18
    for source, (name, comp) in zip((ax4, ax5, ax6), arti_data.items()):
        trace = source.get_position()
        source.set_position([trace_left, trace.y0, trace.x1 - trace_left, trace.height])
        center_y = (trace.y0 + trace.y1) / 2
        ax = fig.add_axes([center_x - width / 2, center_y - height / 2, width, height])
        surface, _ = mne.viz.plot_topomap(
            ica.get_components()[:, comp],
            sensor_positions,
            cmap="RdBu_r",
            axes=ax,
            sensors=False,
            sphere=(0, 0, 0, head_radius),
            extrapolate="head",
            outlines="head",
            res=300,
            contours=0,
            show=False,
        )
        # MNE can expand its default mask to include sensors outside the head circle.
        surface.set_clip_path(Circle((0, 0), head_radius, transform=ax.transData))
        for outline in ax.lines:
            outline.set(color="black", linewidth=0.55)

        ax.text(
            -0.18,
            0.5,
            name,
            transform=ax.transAxes,
            va="center",
            ha="center",
            rotation=90,
            fontsize=fontsize,
        )

    # ICA sources
    sources = ica.get_sources(raw4plot).get_data(picks=list(arti_data.values()))
    window = slice(*raw4plot.time_as_index((T_MIN, T_MAX)))
    for trace, ax in zip(sources, [ax4, ax5, ax6]):
        standardized = (trace - trace.mean()) / trace.std()
        ax.plot(
            raw4plot.times[window] - T_MIN,
            standardized[window],
            color="black",
            alpha=0.7,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.get_yaxis().set_visible(False)
        ax.set_xlim(0, T_MAX - T_MIN)
        ax.set_xticks(np.arange(0, T_MAX - T_MIN + 5, 5))
        if ax != ax6:
            ax.spines["bottom"].set_visible(False)
            ax.get_xaxis().set_visible(False)
        else:
            ax.set_xlabel("Time (s)", fontsize=fontsize)

    # raw data
    offset = 10
    axes = [ax7, ax8]
    for meg_data, eeg_data, ax in zip(
        [pre_data, pos_data], [Epre_data, Epos_data], axes
    ):
        # MEG
        for i in range(len(meg_data[0])):
            ax.plot(
                meg_data[1] - T_MIN,
                meg_data[0][i] + i * offset,
                color=colors[1] if ax == ax7 else colors[2],
                alpha=0.85,
            )
            ax.text(
                meg_data[1][-1] - T_MIN,
                meg_data[0][i][-1] + i * offset + 3,
                f"MEG-{picks_ch[i].split('-')[0]}",
                va="center",
                ha="right",
                color="black",
                fontsize=fontsize - 4,
            )
        # EEG
        eeg_offset = len(meg_data[0]) * offset
        for i in range(len(eeg_data[0])):
            ax.plot(
                eeg_data[1] - T_MIN,
                eeg_data[0][i] + eeg_offset + i * offset,
                color=colors[1] if ax == ax7 else colors[2],
                alpha=0.85,
            )
            ax.text(
                eeg_data[1][-1] - T_MIN,
                eeg_data[0][i][-1] + eeg_offset + i * offset + 4,
                f"EEG-{Epicks_ch[i]}",
                va="center",
                ha="right",
                color="black",
                fontsize=fontsize - 4,
            )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.get_yaxis().set_visible(False)
        ax.set_xlim(0, T_MAX - T_MIN)
        ax.set_xticks(np.arange(0, T_MAX - T_MIN + 5, 5))
        if ax != ax8:
            ax.spines["bottom"].set_visible(False)
            ax.get_xaxis().set_visible(False)
        else:
            ax.set_xlabel("Time (s)", fontsize=fontsize)

    for ax in [ax4, ax5, ax6, ax7, ax8]:
        ax.tick_params(axis="both", labelsize=fontsize - 2)

    ax7.set_title("Raw data", pad=0, fontsize=fontsize)
    ax8.set_title("Cleaned data", pad=0, fontsize=fontsize)
    plt.show()
    return fig


if __name__ == "__main__":
    palette = sns.color_palette(palette="tab20", n_colors=20, desat=1)
    colors = [palette[2], palette[6], palette[4]]
    (meg, preproc_meg), (eeg, preproc_eeg) = example_recordings(cfg_data)
    ica, fit_input = load_ica_example(meg, preproc_meg)
    artifacts = {label: index for label, index, _ in COMPONENTS}
    picks_ch = ["MLF14-4504", "MRF14-4504"]
    Epicks_ch = ["Fp1", "Fp2"]
    pre_data, pos_data = example_traces(meg, preproc_meg, picks_ch)
    Epre_data, Epos_data = example_traces(eeg, preproc_eeg, Epicks_ch)

    fig = make_main_plot(
        T_MIN,
        T_MAX,
        fontsize=FONT_SIZE,
        ica=ica,
        raw4plot=fit_input,
        arti_data=artifacts,
        colors=colors,
        pre_data=pre_data,
        pos_data=pos_data,
        Epre_data=Epre_data,
        Epos_data=Epos_data,
        picks_ch=picks_ch,
        Epicks_ch=Epicks_ch,
    )

    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(
            f"{SAVE_DIR}/ica.svg", dpi=300, bbox_inches="tight", transparent=True
        )
    fig.savefig(f"{SAVE_DIR}/ica.png", dpi=300, bbox_inches="tight", transparent=True)
# %%
