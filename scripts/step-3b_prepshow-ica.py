# %%
from mne_bids import read_raw_bids
import mne
from mne.io import BaseRaw
import numpy as np
import seaborn as sns
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle
from src import DataConfig, PlotConfig
from src.viz.paper_figures import ICA_EXAMPLE, example_recordings
from src.viz.utils import get_2d_pos

cfg_data = DataConfig()
cfg_plot = PlotConfig()
T_MIN = 50
T_MAX = 65
TOPOMAP_AXES_PT = 72
TOPOMAP_TRACE_GAP_PT = 8

ROOT = cfg_data.bids_root
SAVE_DIR = cfg_data.results_root / "prepshow-ica"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

FONT_PATH = cfg_plot.font_path
FONT_SIZE = cfg_plot.font_size
fm.fontManager.addfont(FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=FONT_PATH).get_name()


def align_raw(
    raw: BaseRaw,
    paras: dict[str, float],
) -> BaseRaw:
    raw = raw.copy().load_data()

    dtype = "meg" if "meg" in raw else "eeg" if "eeg" in raw else None
    if dtype == "meg":
        raw = raw.pick_types(meg="mag", ref_meg=False)
    elif dtype == "eeg":
        raw = raw.pick_types(eeg=True)

    raw.resample(paras["sfreq"])
    raw.filter(paras["hfreq"], paras["lfreq"])

    return raw


# %%
def component_(ica, comp):
    return ica.get_components()[:, comp]


def sources_(ica, raw, comp, tlim=(20, 35)):
    ica_ts = ica.get_sources(raw)._data
    mean = np.mean(ica_ts, axis=1, keepdims=True)
    std = np.std(ica_ts, axis=1, keepdims=True)
    ica_ts = (ica_ts - mean) / std
    time_slice = slice(*raw.time_as_index(tlim))
    return ica_ts[comp][time_slice], raw.times[time_slice]


def extract_raw_data(raw, tlim=(20, 35), picks=None):
    raw_copy = raw.copy().pick(picks)
    time_slice = slice(*raw_copy.time_as_index(tlim))
    data = raw_copy.get_data()[:, time_slice]

    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    data = (data - mean) / std
    times = raw_copy.times[time_slice]

    return data, times


# def get_2d_pos(epo):
#     ch_name_picks = mne.pick_channels_regexp(
#         epo.ch_names, regexp='M[LRZ]...')
#     type_picks = mne.pick_types(
#         epo.info, meg=True)
#     picks = np.intersect1d(ch_name_picks, type_picks)
#     intercorr_chn = [epo.ch_names[idx][:5] for idx in picks]
#     original_meg_layout = mne.channels.find_layout(epo.info, ch_type='meg')
#     exclude_list = [x for x in original_meg_layout.names if x[:5] not in intercorr_chn]
#     meg_layout = mne.channels.find_layout(epo.info, ch_type='meg', exclude=exclude_list)
#     pos = meg_layout.pos[:, :2]
#     layout_pos = pos - pos.mean(axis=0)
#     return layout_pos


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
            component_(ica, comp),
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
    for artifact, ax in zip(arti_data.keys(), [ax4, ax5, ax6]):
        ica_artifact = sources_(ica, raw4plot, arti_data[artifact], tlim=(T_MIN, T_MAX))
        ax.plot(ica_artifact[1] - T_MIN, ica_artifact[0], color="black", alpha=0.7)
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
    # %% initialize data
    (meg, preproc_meg), (eeg, preproc_eeg) = example_recordings(cfg_data, ICA_EXAMPLE)
    rawMEG = read_raw_bids(meg)
    rawEEG = read_raw_bids(eeg)

    cleanMEG = mne.io.read_raw(preproc_meg)
    cleanEEG = mne.io.read_raw(preproc_eeg)
    # %% align MEG/EEG's sampling frequency, band pass for comparison and compute PSD
    paras = {
        "lfreq": cleanMEG.info["lowpass"],
        "hfreq": cleanMEG.info["highpass"],
        "sfreq": cleanMEG.info["sfreq"],
    }
    rawMEG = align_raw(rawMEG, paras)
    rawEEG = align_raw(rawEEG, paras)

    # %%
    # To illustrate artifact components, here we extremely decompose the raw data into 100 components.
    # This way, artifacts will be very clear, but there might be multiple same artifacts in one run.
    # This is a controversial issue, so this approach is only for demonstrat the artifact topomap.
    rawMEG_ = rawMEG.copy().filter(1, 100).resample(200)
    ica = mne.preprocessing.ICA(
        n_components=40,
        method="infomax",
        random_state=97,
        fit_params=dict(extended=True),
    )
    ica.fit(rawMEG_)

    artifacts = {
        "cardio": 7,
        "saccade": 0,
        "blink": 2,
    }
    picks_ch = ["MLF14-4504", "MRF14-4504"]
    Epicks_ch = ["Fp1", "Fp2"]

    ch_indx = [rawMEG.ch_names.index(ch) for ch in picks_ch]
    Ech_indx = [rawEEG.ch_names.index(ch) for ch in Epicks_ch]

    pre_data = extract_raw_data(rawMEG, picks=ch_indx, tlim=(T_MIN, T_MAX))
    pos_data = extract_raw_data(cleanMEG, picks=ch_indx, tlim=(T_MIN, T_MAX))
    Epre_data = extract_raw_data(rawEEG, picks=Ech_indx, tlim=(T_MIN, T_MAX))
    Epos_data = extract_raw_data(cleanEEG, picks=Ech_indx, tlim=(T_MIN, T_MAX))

    fig = make_main_plot(
        T_MIN,
        T_MAX,
        fontsize=FONT_SIZE,
        ica=ica,
        raw4plot=rawMEG_,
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
