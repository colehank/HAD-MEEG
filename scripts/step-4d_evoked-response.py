"""Compute video-onset responses and optional manuscript quality tables."""

from __future__ import annotations

import argparse
import json
import tomllib
import warnings
from dataclasses import dataclass
from hashlib import file_digest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pooch
from matplotlib import font_manager
from matplotlib.patches import Circle, ConnectionPatch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
from mne.channels.layout import _find_topomap_coords
from mne.viz.topomap import _make_head_outlines
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

from src import DataConfig, PlotConfig

MODALITIES = ("meg", "eeg")
EXPECTED_SUBJECTS = {
    "meg": {f"sub-{number:02d}" for number in range(1, 31)},
    "eeg": {
        f"sub-{number:02d}" for number in range(1, 32) if number not in {5, 17, 25}
    },
}
CHANNEL_COUNTS = {"meg": 273, "eeg": 60}
TIMES_MS = np.arange(-100, 2001, 4)
TOPOMAP_TIMES_MS = (200, 600, 1000, 1500)
HALF_A_RUNS = (1, 3, 5, 7)
HALF_B_RUNS = (2, 4, 6, 8)
EEG_MISSING_TRIAL_RUN = {"sub-27": 3, "sub-28": 4}
CTF_LAYOUT_URL = (
    "https://raw.githubusercontent.com/fieldtrip/fieldtrip/"
    "8e30ad2348e502fc6a3f5254dfdc7ce59ae70cf3/template/layout/CTF275_helmet.mat"
)
CTF_LAYOUT_SHA256 = "d57da6b9fcab6adc67040dc4560178abaf97da71214bfdf55813f34435c9bc9e"
HEAD_LIMITS = (-1.18, 1.18)
HEAD_LINEWIDTH = 0.55
SENSOR_SPECTRAL_RANGES = {"meg": (0.04, 0.43), "eeg": (0.98, 0.59)}
EVOKED_PANEL_WIDTH_IN = 11.35
EVOKED_AXES_HEIGHT_MM = 48
RELIABILITY_PANEL_HEIGHT_MM = 213.2
RELIABILITY_PANEL_SIZE_IN = (4.65, RELIABILITY_PANEL_HEIGHT_MM / 25.4)
RELIABILITY_X_AXIS_MARGIN_MM = 32
RELIABILITY_LABEL_MARGIN_MM = 22


@dataclass(frozen=True)
class EvokedSummary:
    names: np.ndarray
    xy: np.ndarray
    rim: np.ndarray
    evoked: np.ndarray
    traces: np.ndarray


def load_ctf_template():
    """Cache the FieldTrip layout when available."""
    try:
        path = pooch.retrieve(
            CTF_LAYOUT_URL,
            known_hash=CTF_LAYOUT_SHA256,
            fname="CTF275_helmet.mat",
            path=pooch.os_cache("had-meeg") / "layouts",
            downloader=pooch.HTTPDownloader(timeout=5),
        )
        return loadmat(path, simplify_cells=True)["lay"]
    except (OSError, ValueError, KeyError, MatReadError):
        warnings.warn(
            "Using the built-in MNE CTF layout.", RuntimeWarning, stacklevel=2
        )
        return None


def channel_key(name):
    return name.split("-", 1)[0]


def sensor_layout(info, modality, ctf_template):
    if modality == "meg" and ctf_template is not None:
        scale = np.abs(np.concatenate(ctf_template["outline"])).max()
        by_name = dict(zip(ctf_template["label"], ctf_template["pos"], strict=True))
        xy = np.array([by_name[channel_key(name)] for name in info.ch_names]) / scale
        return xy, ctf_template["mask"] / scale

    if modality == "meg":
        layout = mne.channels.find_layout(info, ch_type="meg", exclude=[])
        centers = layout.pos[:, :2] + layout.pos[:, 2:] / 2
        by_name = dict(zip(map(channel_key, layout.names), centers, strict=True))
        xy = np.array([by_name[channel_key(name)] for name in info.ch_names])
    else:
        xy = _find_topomap_coords(
            info,
            np.arange(len(info.ch_names)),
            sphere=(0, 0, 0.04, 0.095),
        )
    xy -= (xy.max(axis=0) + xy.min(axis=0)) / 2
    xy = 0.95 * xy / np.linalg.norm(xy, axis=1).max()
    return xy, np.empty((0, 2))


def compute_responses(epochs_dir, ctf_template, *, include_evoked=True):
    """Compute the evoked waveforms, strength traces, and within-person split correlations."""
    summaries, reliability, sensor_reliability = {}, [], []
    time_reliability = []
    onset = np.searchsorted(TIMES_MS, 0)
    for modality in MODALITIES:
        paths = sorted(epochs_dir.glob(f"sub-*_epo_{modality}.fif"))
        subjects = [path.name.split("_", 1)[0] for path in paths]
        if (
            len(subjects) != len(EXPECTED_SUBJECTS[modality])
            or set(subjects) != EXPECTED_SUBJECTS[modality]
        ):
            raise ValueError(
                f"{epochs_dir} does not contain the expected {modality.upper()} paper cohort."
            )
        responses, traces = [], []
        for index, (subject, path) in enumerate(zip(subjects, paths, strict=True)):
            epochs = mne.read_epochs(path, preload=True, proj=False, verbose="ERROR")
            subject_info = epochs.info["subject_info"] or {}
            if subject_info.get("his_id") != subject:
                raise ValueError(
                    f"Participant ID in the FIF header does not match {path.name}."
                )
            if len(epochs.ch_names) != CHANNEL_COUNTS[modality]:
                raise ValueError(
                    f"Unexpected {modality.upper()} channel count in {path.name}."
                )
            np.testing.assert_allclose(
                epochs.times * 1000,
                TIMES_MS,
                rtol=0,
                atol=1e-8,
                err_msg=path.name,
            )
            metadata = epochs.metadata
            if (
                metadata is None
                or not {"event_name", "run"}.issubset(metadata.columns)
                or set(metadata.event_name) != {"video_on"}
            ):
                raise ValueError(f"Expected video-onset trial metadata in {path.name}.")
            runs = metadata.run.to_numpy()
            if set(runs) != set(range(1, 9)):
                raise ValueError(f"Expected eight runs in {path.name}.")
            half_a = np.isin(runs, HALF_A_RUNS)
            counts = (int(half_a.sum()), int((~half_a).sum()))
            missing_run = (
                EEG_MISSING_TRIAL_RUN.get(subject) if modality == "eeg" else None
            )
            expected = tuple(
                360 - int(missing_run in half) for half in (HALF_A_RUNS, HALF_B_RUNS)
            )
            if counts != expected:
                raise ValueError(
                    f"Unexpected split counts {counts} in {path.name}. Check the epochs revision."
                )

            if index == 0:
                names = np.asarray(epochs.ch_names)
                keys = [channel_key(name) for name in names]
                if include_evoked:
                    xy, rim = sensor_layout(epochs.info, modality, ctf_template)
            channel_order = {
                channel_key(name): i for i, name in enumerate(epochs.ch_names)
            }
            if len(channel_order) != len(keys) or set(channel_order) != set(keys):
                raise ValueError(
                    f"Channel names in {path.name} differ from the reference."
                )

            data = epochs.get_data(copy=False)
            # Reliability uses the signed epoch data. The EEG spatial centering
            # below applies to the visualization and GFP calculation.
            a = data[half_a, :, onset:].mean(axis=0)
            b = data[~half_a, :, onset:].mean(axis=0)
            pearson_r = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            if not np.isfinite(pearson_r):
                raise ValueError(f"Nonfinite split-half correlation in {path.name}.")

            # At each time point, Pearson r compares the two sensor patterns.
            spatial_a = a - a.mean(axis=0)
            spatial_b = b - b.mean(axis=0)
            spatial_norm = np.linalg.norm(spatial_a, axis=0) * np.linalg.norm(
                spatial_b, axis=0
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                per_time_r = np.einsum("ij,ij->j", spatial_a, spatial_b) / spatial_norm
            if not np.isfinite(per_time_r).all():
                raise ValueError(
                    f"Nonfinite time-resolved split-half correlation in {path.name}."
                )
            time_reliability.append(
                pd.DataFrame(
                    {
                        "participant": subject,
                        "modality": modality.upper(),
                        "time_ms": TIMES_MS[onset:],
                        "pearson_r": np.clip(per_time_r, -1, 1),
                    }
                )
            )

            a -= a.mean(axis=1, keepdims=True)
            b -= b.mean(axis=1, keepdims=True)
            denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                per_sensor_r = np.einsum("ij,ij->i", a, b) / denominator
            if not np.isfinite(per_sensor_r).all():
                raise ValueError(
                    f"Nonfinite sensor split-half correlation in {path.name}."
                )
            sensor_reliability.append(
                pd.DataFrame(
                    {
                        "participant": subject,
                        "modality": modality.upper(),
                        "sensor": [channel_key(name) for name in epochs.ch_names],
                        "fif_channel": epochs.ch_names,
                        "pearson_r": np.clip(per_sensor_r, -1, 1),
                        "n_half_a": counts[0],
                        "n_half_b": counts[1],
                        "n_time_samples": a.shape[1],
                    }
                )
            )

            if include_evoked:
                evoked = data.mean(axis=0)[[channel_order[key] for key in keys]]
                if modality == "eeg":
                    evoked -= evoked.mean(axis=0)
                responses.append(evoked)
                traces.append(np.sqrt(np.mean(np.square(evoked), axis=0)))
            del data, epochs
            with path.open("rb") as stream:
                source_sha256 = file_digest(stream, "sha256").hexdigest()
            reliability.append(
                {
                    "participant": subject,
                    "modality": modality.upper(),
                    "pearson_r": pearson_r,
                    "n_half_a": counts[0],
                    "n_half_b": counts[1],
                    "half_a_runs": ",".join(map(str, HALF_A_RUNS)),
                    "half_b_runs": ",".join(map(str, HALF_B_RUNS)),
                    "epochs_file": path.name,
                    "epochs_sha256": source_sha256,
                }
            )

        if include_evoked:
            summaries[modality] = EvokedSummary(
                names,
                xy,
                rim,
                np.mean(responses, axis=0),
                np.asarray(traces),
            )
        print(
            f"Computed {modality.upper()} from {len(paths)} participants.", flush=True
        )
    return (
        summaries,
        pd.DataFrame(reliability),
        pd.concat(sensor_reliability, ignore_index=True),
        pd.concat(time_reliability, ignore_index=True),
    )


def plot_sensor_layout(ax, summary, colors, modality):
    if summary.rim.size:
        ax.plot(*summary.rim.T, color="black", lw=HEAD_LINEWIDTH)
    else:
        ax.add_patch(
            Circle((0, 0), 1, fill=False, edgecolor="black", lw=HEAD_LINEWIDTH)
        )
    sphere = np.array([0, 0.09, 0, 0.72])
    outlines = _make_head_outlines(sphere, summary.xy, "head", sphere[:2])
    for part in ("head", "nose", "ear_left", "ear_right"):
        ax.plot(*outlines[part], color="black", lw=HEAD_LINEWIDTH)
    point_size = 2.60 if modality == "meg" else 10.08
    ax.scatter(*summary.xy.T, c=colors, s=point_size, edgecolors="none", zorder=3)
    ax.set(xlim=HEAD_LIMITS, ylim=HEAD_LIMITS, aspect="equal")
    ax.set_axis_off()


def plot_evoked_panel(summary, modality):
    """Render one waveform panel with topomaps and the sensor inset."""
    meg = modality == "meg"
    # The MEG panel gives up the space for the shared time-axis title.
    height_mm, bottom_mm = (93.6, 14) if meg else (101.6, 22)
    width_mm = EVOKED_PANEL_WIDTH_IN * 25.4
    fig = plt.figure(figsize=(EVOKED_PANEL_WIDTH_IN, height_mm / 25.4), layout="none")
    left, width = 0.094, 0.880
    bottom = bottom_mm / height_mm
    height = EVOKED_AXES_HEIGHT_MM / height_mm
    ax = fig.add_axes([left, bottom, width, height], label=modality)
    y = summary.xy[:, 1]
    start, stop = SENSOR_SPECTRAL_RANGES[modality]
    colors = mpl.colormaps["Spectral"](
        start + (y - y.min()) / np.ptp(y) * (stop - start)
    )
    ax.set_xlim(TIMES_MS[0], TIMES_MS[-1])
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_ylabel(f"{modality.upper()} evoked response\n(z-score)")
    ax.yaxis.set_label_coords(-0.041, 0.5)
    ax.yaxis.set_major_locator(MultipleLocator(1 if meg else 2))
    ax.set_axisbelow(True)
    if not meg:
        ax.set_xlabel("Time (ms)", labelpad=4)
    ax.axhline(0, color="dimgray", lw=0.65, zorder=1)
    for waveform, color in zip(summary.evoked, colors, strict=True):
        ax.plot(
            TIMES_MS,
            waveform,
            color=color,
            lw=0.30,
            alpha=0.30 if meg else 0.54,
            zorder=2,
        )

    mean = summary.traces.mean(axis=0)
    sem = summary.traces.std(axis=0, ddof=1) / np.sqrt(len(summary.traces))
    upper = mean + sem
    offset = 0.5 * np.floor((summary.evoked.min(axis=0) - upper).min() / 0.5 - 0.2)
    step = 0.25 if meg else 0.5
    ax.set_ylim(offset, step * np.ceil(summary.evoked.max() / step))
    ax.fill_between(
        TIMES_MS,
        offset + (mean - sem),
        offset + upper,
        color="#777777",
        alpha=0.28,
        linewidth=0,
        zorder=1.5,
    )
    ax.plot(TIMES_MS, offset + mean, color="#555555", lw=1.35, zorder=3)
    onset = np.searchsorted(TIMES_MS, 0)
    ax.annotate(
        "RMS" if meg else "GFP",
        (0, offset + mean[onset]),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color="#555555",
        fontsize=14,
    )

    map_indices = np.searchsorted(TIMES_MS, TOPOMAP_TIMES_MS)
    values = summary.evoked[:, map_indices]
    limit = np.ceil(np.abs(values).max() * 10) / 10
    map_size_mm, map_gap_mm = 21, 11
    bar_width_mm, bar_height_mm, bar_tick_margin_mm = 30, 1.55, 4.5
    map_width, map_height = map_size_mm / width_mm, map_size_mm / height_mm
    map_bottom = bottom + height + 4.8 / height_mm
    map_pitch_mm = map_size_mm + map_gap_mm
    maps_span_mm = len(map_indices) * map_pitch_mm
    group_width_mm = maps_span_mm + bar_width_mm + 2 * bar_tick_margin_mm
    group_left = left + (width - group_width_mm / width_mm) / 2
    map_centers = (
        group_left
        + (np.arange(len(map_indices)) * map_pitch_mm + map_size_mm / 2) / width_mm
    )
    for column, time in enumerate(TOPOMAP_TIMES_MS):
        ax.axvline(time, color="#777777", lw=0.55, ls=(0, (2, 2)), zorder=3.5)
        topo = fig.add_axes(
            [map_centers[column] - map_width / 2, map_bottom, map_width, map_height],
            label=f"{modality}-map-{column}",
        )
        surface, _ = mne.viz.plot_topomap(
            values[:, column],
            summary.xy,
            axes=topo,
            show=False,
            cmap="RdBu_r",
            vlim=(-limit, limit),
            sphere=(0, 0, 0, 1),
            extrapolate="head",
            border="mean",
            sensors=False,
            outlines="head",
            contours=0,
            res=360,
        )
        topo.set(xlim=HEAD_LIMITS, ylim=HEAD_LIMITS)
        for outline in topo.lines:
            outline.set(color="black", linewidth=HEAD_LINEWIDTH)
        topo.set_title(f"{time} ms", pad=2, fontsize=14)
        fig.add_artist(
            ConnectionPatch(
                xyA=(time, 1),
                coordsA=ax.get_xaxis_transform(),
                xyB=(0.5, 0.07),
                coordsB=topo.transAxes,
                shrinkA=0,
                shrinkB=2,
                color="#777777",
                linewidth=0.55,
                clip_on=False,
                zorder=2,
            )
        )

    bar_height = bar_height_mm / height_mm
    cax = fig.add_axes(
        [
            group_left + (maps_span_mm + bar_tick_margin_mm) / width_mm,
            map_bottom + (map_height - bar_height) / 2,
            bar_width_mm / width_mm,
            bar_height,
        ]
    )
    colorbar = fig.colorbar(
        surface,
        cax=cax,
        orientation="horizontal",
        ticks=[-limit, 0, limit],
        format="%g",
    )
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=2, pad=2, labelsize=12)
    cax.set_title("z-score", pad=5, fontsize=14)

    inset_width = 23 / (width * width_mm)
    inset_height = 23 / EVOKED_AXES_HEIGHT_MM
    inset = ax.inset_axes(
        [
            -TIMES_MS[0] / np.ptp(TIMES_MS) - inset_width / 2,
            1 - 1.3 / EVOKED_AXES_HEIGHT_MM - inset_height / 2,
            inset_width,
            inset_height,
        ],
        label=f"{modality}-sensors",
    )
    plot_sensor_layout(inset, summary, colors, modality)
    return fig


def scatter_positions(ax, values, column, marker_area):
    """Position nearby points in horizontal lanes without changing any r."""
    positions, pixels = {}, []
    lanes = [0] + [sign * lane for lane in range(1, 17) for sign in (1, -1)]
    clearance = (np.sqrt(marker_area) + 0.5) * ax.figure.dpi / 72
    for subject, value in values.sort_values().items():
        for lane in lanes:
            xy = (column + lane * 0.023, value)
            center = ax.transData.transform(xy)
            if all(np.linalg.norm(center - other) >= clearance for other in pixels):
                break
        else:
            raise ValueError(f"No room to draw the scatter marker for {subject}.")
        positions[subject] = xy
        pixels.append(center)
    return positions


def plot_reliability_panel(table, colors):
    """Draw paired participant dots and Tukey boxes across the y-axis break."""
    scores = table.pivot(index="participant", columns="modality", values="pearson_r")
    columns = ("MEG", "EEG")
    fig = plt.figure(figsize=RELIABILITY_PANEL_SIZE_IN, layout="none")
    left = 1.05 / RELIABILITY_PANEL_SIZE_IN[0]
    width = 3.28 / RELIABILITY_PANEL_SIZE_IN[0]
    bottom = RELIABILITY_X_AXIS_MARGIN_MM / RELIABILITY_PANEL_HEIGHT_MM
    height = 1 - bottom - 5.8 / RELIABILITY_PANEL_HEIGHT_MM
    low = fig.add_axes([left, bottom, width, height * 0.22], label="split-half-lower")
    high = fig.add_axes(
        [left, bottom + height * 0.26, width, height * 0.74],
        label="split-half",
        sharex=low,
    )
    values = table["pearson_r"]
    upper_start = 0.79
    lower_end = 0.77
    inside_break = values[(values > lower_end) & (values < upper_start)]
    if not inside_break.empty:
        lower_end = (inside_break.max() + upper_start) / 2
    lower_start = 0.33
    minimum = values.min()
    if minimum < lower_start:
        lower_start = np.floor(10 * minimum) / 10
    low.set(xlim=(-0.43, 1.43), ylim=(lower_start, lower_end))
    low.set_xticks([0, 1], columns)
    low.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    low.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    label_space = RELIABILITY_X_AXIS_MARGIN_MM - RELIABILITY_LABEL_MARGIN_MM
    low.tick_params(axis="x", length=2.5, pad=2.5 + label_space * 72 / 25.4)
    high.set_ylim(upper_start, 1.0)
    high.set_yticks([0.8, 0.9, 1.0], ["0.8", "0.9", "1"])
    high.set_ylabel(r"Split-half reliability (Pearson $r$)")
    high.yaxis.label.set_y((0.50 - 0.26) / 0.74)
    high.spines["bottom"].set_visible(False)
    high.tick_params(axis="x", bottom=False, labelbottom=False)
    for ax, edge in ((high, 0), (low, 1)):
        ax.patch.set_visible(False)
        ax.tick_params(axis="y", length=3, pad=4)
        ax.plot(
            [0],
            [edge],
            transform=ax.transAxes,
            clip_on=False,
            linestyle="none",
            marker=[(-1, -0.5), (1, 0.5)],
            markersize=9,
            color="black",
            markeredgewidth=0.8,
        )

    locations = {}
    marker_area = 44
    for column, modality in enumerate(columns):
        values = scores[modality].dropna()
        color = colors[modality.lower()]
        locations[modality] = {}
        for ax in (high, low):
            visible = values[values.between(*ax.get_ylim())]
            points = scatter_positions(ax, visible, column, marker_area)
            if points:
                ax.scatter(
                    *np.array(list(points.values())).T,
                    s=marker_area,
                    color=color,
                    edgecolors="white",
                    lw=0.35,
                    zorder=4,
                )
            locations[modality].update(
                {subject: (ax, xy) for subject, xy in points.items()}
            )
        if len(locations[modality]) != len(values):
            raise ValueError(
                f"The broken axis would hide an observed {modality} correlation."
            )
        high.boxplot(
            values.to_numpy(),
            positions=[column],
            widths=0.45,
            whis=1.5,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            boxprops=dict(
                facecolor=mpl.colors.to_rgba(color, 0.16),
                edgecolor=color,
                linewidth=1.0,
                zorder=1.5,
            ),
            whiskerprops=dict(color=color, linewidth=1.0, zorder=1.5),
            capprops=dict(color=color, linewidth=1.0, zorder=1.5),
            medianprops=dict(color="#222222", linewidth=1.8, zorder=3),
        )

    line_style = dict(color="#a3a3a3", alpha=0.52, lw=0.55)
    for subject in scores.dropna().index:
        (meg_ax, meg_xy), (eeg_ax, eeg_xy) = (
            locations[modality][subject] for modality in columns
        )
        if meg_ax is eeg_ax:
            meg_ax.plot(*np.array([meg_xy, eeg_xy]).T, zorder=2, **line_style)
        else:
            fig.add_artist(
                ConnectionPatch(
                    xyA=meg_xy,
                    xyB=eeg_xy,
                    coordsA=meg_ax.transData,
                    coordsB=eeg_ax.transData,
                    connectionstyle="arc3,rad=0",
                    shrinkA=0,
                    shrinkB=0,
                    clip_on=False,
                    zorder=-1,
                    **line_style,
                )
            )
    return fig


def figure_style(config):
    font_manager.fontManager.addfont(config.font_path)
    face = font_manager.FontProperties(fname=config.font_path).get_name()
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [face, "Arial", "DejaVu Sans"],
        "font.size": 18,
        "axes.labelsize": 20,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.linewidth": 0.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }


def save_panel(fig, stem):
    for extension, dpi in ((".png", 360), (".pdf", 600), (".svg", 600)):
        fig.savefig(stem.with_suffix(extension), dpi=dpi, transparent=True)
    plt.close(fig)


def export_quality_data(config, epochs_dir, output):
    """Recompute the source tables for Figures 6 and 7 without changing the archives."""
    from src.evo.snr import score_participant
    from src.viz.paper_figures import FIGURE_RESOURCES

    style = tomllib.loads((FIGURE_RESOURCES / "figure_style.toml").read_text())[
        "quality"
    ]
    intervals = [*style["windows_ms"], style["overall_ms"]]
    accuracy = import_module("scripts.step-4b_basic-accuracy").accuracy_table(config)
    analyzer, _, _ = import_module("scripts.step-4a_basic-head").analyze_head_motion(
        config
    )
    motion = analyzer.head_motion.sort_values(["subjects", "session", "run"])
    if len(accuracy) != 464 or len(motion) != 210:
        raise ValueError(
            "Expected all 464 detailed event runs and 210 successive MEG run pairs."
        )

    scores, windows, layouts = [], [], []
    template = load_ctf_template()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        for mod in ("eeg", "meg"):
            for subject in sorted(EXPECTED_SUBJECTS[mod]):
                path = epochs_dir / f"{subject}_epo_{mod}.fif"
                epochs = mne.read_epochs(
                    path, preload=False, proj=False, verbose="ERROR"
                )
                expected = 720 - int(mod == "eeg" and subject in EEG_MISSING_TRIAL_RUN)
                if (
                    (epochs.info["subject_info"] or {}).get("his_id") != subject
                    or len(epochs) != expected
                    or len(epochs.ch_names) != CHANNEL_COUNTS[mod]
                    or epochs.info["bads"]
                    or epochs.info["sfreq"] != 250
                    or not np.allclose(epochs.times * 1000, TIMES_MS, atol=1e-8, rtol=0)
                    or set(epochs.metadata.event_name) != {"video_on"}
                ):
                    raise ValueError(
                        f"Unexpected participant, channels or trials in {path}."
                    )
                table, by_window = score_participant(
                    epochs, subject, mod, intervals, work
                )
                scores.append(table)
                windows.extend(by_window)
                if subject == "sub-01":
                    xy, _ = sensor_layout(epochs.info, mod, template)
                    layout = table[["participant", "modality", "sensor"]].assign(
                        x=xy[:, 0], y=xy[:, 1]
                    )
                    layouts.append(layout)
                elif set(table.sensor) != set(layout.sensor):
                    raise ValueError(f"Channel names differ in {path}.")

        maps = (
            pd.concat(windows)
            .groupby(["modality", "window_id", "sensor"], as_index=False)
            .agg(mean_snr_db=("snr_db", "mean"))
        )
        tables = {
            "accuracy.csv": accuracy,
            "head-motion.csv": motion,
            "snr-by-sensor.tsv": pd.concat(scores).sort_values(
                ["modality", "participant", "sensor"]
            ),
            "snr-maps.tsv": maps,
            "sensor-layouts.tsv": pd.concat(layouts),
        }
        hashes = {}
        for name, table in tables.items():
            table.to_csv(
                work / name,
                index=False,
                sep="\t" if name.endswith(".tsv") else ",",
                float_format="%.12g",
            )
            with (work / name).open("rb") as stream:
                hashes[name] = file_digest(stream, "sha256").hexdigest()
        manifest = {
            "method": "Within-participant all-trial evoked RMS in response window divided by its baseline temporal SD (ddof=0), converted by 20 log10; sensor dB values averaged across participants for maps.",
            "sampling_hz": 250,
            "baseline_ms": [-100, 0],
            "overall_ms": intervals[-1],
            "windows_ms": intervals[:-1],
            "overall_window_id": len(intervals),
            "inputs": hashes,
            "head_motion_unit": "cm",
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in [*tables, "manifest.json"]:
            (work / name).replace(output / name)
    print(f"Saved Figure 6 and 7 inputs to {output.resolve()}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs-dir", type=Path, help="Override the shared epochs directory."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override the default evoked-response results directory.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--quality-data",
        action="store_true",
        help="Rebuild Figure 6 and 7 tables from raw MEG headers, events and epochs.",
    )
    mode.add_argument(
        "--scores-only",
        action="store_true",
        help="Write the split-half tables without rendering evoked-response panels.",
    )
    args = parser.parse_args()
    epochs_dir, output_dir = args.epochs_dir, args.output_dir
    if args.quality_data:
        config = DataConfig()
        export_quality_data(
            config,
            epochs_dir or config.derivatives_root / "epochs",
            output_dir or config.results_root / "quality-data",
        )
        return
    if epochs_dir is None or output_dir is None:
        config = DataConfig()
        epochs_dir = epochs_dir or config.derivatives_root / "epochs"
        output_dir = output_dir or config.results_root / "evoked-response"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.switch_backend("Agg")
    template = None if args.scores_only else load_ctf_template()
    summaries, reliability, sensor_reliability, time_reliability = compute_responses(
        epochs_dir, template, include_evoked=not args.scores_only
    )
    reliability.to_csv(
        output_dir / "split-half.tsv", sep="\t", index=False, float_format="%.12g"
    )
    sensor_reliability.to_csv(
        output_dir / "split-half-by-sensor.tsv",
        sep="\t",
        index=False,
        float_format="%.10g",
    )
    time_reliability.to_csv(
        output_dir / "split-half-by-time.tsv",
        sep="\t",
        index=False,
        float_format="%.10g",
    )
    if args.scores_only:
        print(f"Saved split-half tables to {output_dir.resolve()}.")
        return

    config = PlotConfig()
    with mpl.rc_context(figure_style(config)):
        for modality, summary in summaries.items():
            save_panel(
                plot_evoked_panel(summary, modality), output_dir / f"evoked-{modality}"
            )
        save_panel(
            plot_reliability_panel(reliability, config.colors),
            output_dir / "evoked-reliability",
        )
    arrays = {
        f"{modality}_{name}": value
        for modality, summary in summaries.items()
        for name, value in vars(summary).items()
    }
    np.savez_compressed(output_dir / "evoked-source.npz", times_ms=TIMES_MS, **arrays)
    print(
        f"Saved three validation panels and their source data to {output_dir.resolve()}."
    )


if __name__ == "__main__":
    main()
