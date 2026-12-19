"""Render Figures 6 and 7 from compact, versioned participant-quality tables."""

from hashlib import sha256
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.textpath import TextToPath
from fontTools.ttLib import TTCollection
from lxml import etree as ET
import mne
from mne.viz.topomap import _make_head_outlines
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial import ConvexHull

from src import PlotConfig
from . import FIGURE_RESOURCES
from .ellipsis import ellipsis_dimensions, ellipsis_geometry
from .panels import QUALITY_SOURCE
from ..participant_quality import (
    plot_participant_violins,
    set_subject_ticks,
    single_modality_labels,
    _add_modality_letter,
)

QUALITY_DATA = FIGURE_RESOURCES / "quality-data"
HEAD_LIMITS = (-1.18, 1.18)
HEAD_LINEWIDTH = 0.55


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _topomap_cmap(style):
    if style.get("cmap_base"):
        saturation = float(style.get("cmap_saturation", 1))
        assert 0 <= saturation <= 1
        base = mpl.colormaps[style["cmap_base"]].resampled(512)
        colors = [
            sns.desaturate(rgb[:3], saturation) for rgb in base(np.linspace(0, 1, 512))
        ]
        return LinearSegmentedColormap.from_list(style["cmap"], colors, N=512)
    anchors = style.get("cmap_anchors")
    if anchors is None:
        return sns.color_palette(style["cmap"], as_cmap=True)
    positions = [float(position) for position, _ in anchors]
    assert positions[0] == 0 and positions[-1] == 1
    assert all(a < b for a, b in zip(positions, positions[1:]))
    resolved = []
    for position, color in anchors:
        if color in {"modality:eeg", "modality:meg"}:
            modality = color.split(":", 1)[1]
            color = mpl.colors.to_hex(
                sns.desaturate(PlotConfig().colors[modality], 0.75)
            )
        resolved.append((float(position), color))
    return LinearSegmentedColormap.from_list(style["cmap"], resolved, N=512)


def _register_font(style, cache):
    cache.mkdir(exist_ok=True)
    collection = TTCollection(PlotConfig().font_path)
    for name in ("Helvetica", "Helvetica-Bold"):
        face = next(
            face for face in collection.fonts if face["name"].getDebugName(6) == name
        )
        face.recalcTimestamp = False
        path = cache / f"{name}.ttf"
        face.save(path)
        font_manager.fontManager.addfont(path)
    collection.close()


def _targets(style):
    return dict(
        width_mm=style["width_mm"],
        row_height_mm=style["row_height_mm"],
        participant_axis_bounds_mm=[style["plot_left_mm"], style["plot_right_mm"]],
        participant_plot_bottom_mm=style["plot_bottom_mm"],
        participant_plot_height_mm=style["plot_height_mm"],
        ylabel_x_mm=style["plot_left_mm"] - style["layout"]["y_label_gap_mm"],
    )


def _place_y_title(
    panel, center_y_mm, targets, sizes, *, text="SNR (dB)", gid="snr-map-y-title"
):
    title = panel.text(
        targets["ylabel_x_mm"] / targets["width_mm"],
        center_y_mm / targets["row_height_mm"],
        text,
        rotation=90,
        ha="center",
        va="center",
        fontsize=sizes["axis"],
    )
    title.set_gid(gid)
    return title


def _load_tables(directory, style):
    required = [
        "accuracy.csv",
        "head-motion.csv",
        "snr-by-sensor.tsv",
        "snr-maps.tsv",
        "sensor-layouts.tsv",
        "manifest.json",
    ]
    for name in required:
        if not (directory / name).is_file():
            raise FileNotFoundError(
                f"Participant quality plotting table missing: {directory / name}"
            )
    metadata = json.loads((directory / "manifest.json").read_text())
    for name, checksum in metadata["inputs"].items():
        if _digest(directory / name) != checksum:
            raise ValueError(
                f"Participant quality source checksum differs: {directory / name}; update its manifest with recomputed inputs."
            )
    if (
        metadata["windows_ms"] != style["windows_ms"]
        or metadata["overall_ms"] != style["overall_ms"]
        or metadata["overall_window_id"] != len(style["windows_ms"]) + 1
    ):
        raise ValueError(
            "Figure 7 windows in the style must match the SNR analysis tables."
        )
    accuracy = pd.read_csv(directory / "accuracy.csv")
    head = pd.read_csv(directory / "head-motion.csv")
    scores = pd.read_csv(directory / "snr-by-sensor.tsv", sep="\t")
    maps = pd.read_csv(directory / "snr-maps.tsv", sep="\t")
    coords = pd.read_csv(directory / "sensor-layouts.tsv", sep="\t")
    assert (
        len(accuracy) == 464
        and len(head) == 210
        and len(scores) == 9870
        and len(maps) == len(coords) * (len(style["windows_ms"]) + 1)
        and len(coords) == 333
    )
    assert not maps.duplicated(["modality", "window_id", "sensor"]).any()
    expected = {"MEG": set(range(1, 31)), "EEG": set(range(1, 32)) - {5, 17, 25}}
    for modality, subjects in expected.items():
        assert set(scores.loc[scores.modality.eq(modality), "subject"]) == subjects
        assert (
            set(accuracy.loc[accuracy.modality.eq(modality), "sub"].astype(int))
            == subjects
        )
    return accuracy, head, scores, maps, coords, metadata


@lru_cache(maxsize=1)
def _ctf_layout_template():
    return import_module("scripts.step-4d_evoked-response").load_ctf_template()


def _sensor_layout_geometry(ref):
    """Return the layout rim and orientation outlines in the existing coordinates."""
    xy = ref[["x", "y"]].to_numpy()
    meg = str(ref.index[0]).startswith("M")
    template = _ctf_layout_template() if meg else None
    if template is not None:
        by_name = dict(zip(template["label"], template["pos"], strict=True))
        native = np.array([by_name[name] for name in ref.index])
        design = np.c_[native, np.ones(len(native))]
        transform, *_ = np.linalg.lstsq(design, xy, rcond=None)
        # The plotting table and the CTF template differ only in global scale
        # and translation. Never warp sensor positions to fit an outline.
        np.testing.assert_allclose(design @ transform, xy, atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            transform[:2], np.eye(2) * transform[0, 0], atol=1e-8, rtol=0
        )

        def convert(points):
            return np.c_[points, np.ones(len(points))] @ transform

        rim = convert(template["mask"])
        parts = [
            convert(part)
            for index, part in enumerate(template["outline"])
            if index != 1
        ]
    else:
        rim = xy[ConvexHull(xy).vertices]
        # Same orientation sketch as the existing sensor-layout inset. It does
        # not constrain the interpolation or denote an anatomical boundary.
        sphere = np.array([0, 0.09, 0, 0.72])
        outlines = _make_head_outlines(sphere, xy, "head", sphere[:2])
        parts = [
            np.asarray(outlines[name]).T
            for name in ("head", "nose", "ear_left", "ear_right")
        ]
    closed = np.vstack([rim, rim[0]])
    from matplotlib.path import Path as MplPath

    assert MplPath(closed).contains_points(xy, radius=1e-7).all()
    assert np.abs(closed).max() < HEAD_LIMITS[1]
    return closed, parts


def _plot_snr_topomap(ax, data, ref, cmap, limits, style):
    sensor_extent = style.get("topomap_extent") == "sensors"
    if sensor_extent:
        rim, orientation = _sensor_layout_geometry(ref)
        radius = float(np.linalg.norm(rim, axis=1).max())
        outlines = {
            "mask_pos": rim.T,
            "clip_radius": (radius, radius),
            "clip_origin": (0, 0),
        }
    else:
        outlines = "head"
    image, contour = mne.viz.plot_topomap(
        data,
        ref[["x", "y"]].to_numpy(),
        axes=ax,
        show=False,
        cmap=cmap,
        vlim=limits,
        sphere=(0, 0, 0, 1),
        extrapolate="local" if sensor_extent else "head",
        border="mean",
        image_interp="linear",
        sensors=False,
        outlines=outlines,
        contours=0,
        res=250,
    )
    if sensor_extent:
        boundary = Polygon(
            rim,
            closed=True,
            fill=False,
            edgecolor="black",
            linewidth=HEAD_LINEWIDTH,
            transform=ax.transData,
            zorder=4,
        )
        ax.add_patch(boundary)
        image.set_clip_path(boundary)
        for part in orientation:
            ax.plot(*part.T, color="black", linewidth=HEAD_LINEWIDTH, zorder=4)
        ax._had_sensor_rim = rim
    return image, contour


def _modality_legend(ax, style, *, loc, bbox_to_anchor):
    return ax.legend(
        ncols=2,
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        frameon=False,
        fontsize=style["typography"]["legend"],
        title=None,
        borderaxespad=0,
        borderpad=0,
        handlelength=style["legend_handlelength"],
        handletextpad=style["legend_handletextpad"],
        columnspacing=style["legend_columnspacing"],
    )


def _plot_snr_violin(fig, scores, style, *, extra_height_mm=0):
    TARGETS = _targets(style)
    WIDTH = style["width_mm"]
    HEIGHT = style["row_height_mm"] + extra_height_mm
    SIZES = style["typography"]
    palette = {mod.upper(): color for mod, color in PlotConfig().colors.items()}
    # Same horizontal plotting bounds as Figure 6 participant panels.
    plot_left, plot_right = TARGETS["participant_axis_bounds_mm"]
    ax = fig.add_axes(
        [
            plot_left / WIDTH,
            TARGETS["participant_plot_bottom_mm"] / HEIGHT,
            (plot_right - plot_left) / WIDTH,
            (TARGETS["participant_plot_height_mm"] + extra_height_mm) / HEIGHT,
        ]
    )
    plot_participant_violins(ax, scores, x="subject", y="snr_db", palette=palette)
    ax.set_ylabel("")
    lo, hi = scores.snr_db.min(), scores.snr_db.max()
    upper = style["snr_upper_db"]
    if hi > upper:
        raise ValueError(f"Figure 7a SNR maximum {hi:.2f} dB exceeds {upper} dB.")
    ax.set_ylim(min(0, 10 * np.floor(lo / 10)), upper)
    ax.set_yticks(style["snr_ticks_db"])
    ax.set_ylabel("SNR (dB)", fontsize=SIZES["axis"])
    meg = set(scores.loc[scores.modality.eq("MEG"), "subject"])
    eeg = set(scores.loc[scores.modality.eq("EEG"), "subject"])
    set_subject_ticks(ax)
    labels = ax.child_axes[0]
    labels.tick_params(axis="x", labelsize=SIZES["tick"], pad=6)
    labels.set_xlabel("Participants", fontsize=SIZES["axis"], labelpad=7)
    measure = TextToPath().get_text_width_height_descent
    modality_labels = single_modality_labels(meg, eeg)
    for subject, label in zip(range(1, 32), labels.get_xticklabels()):
        if subject in modality_labels:
            _add_modality_letter(ax, label, modality_labels[subject], measure)
    for text in ax.texts:
        if text.get_text() in {"M", "E"}:
            text.set_fontsize(SIZES["superscript"])
    _modality_legend(
        ax,
        style,
        loc="upper right",
        bbox_to_anchor=(1, 0.99),
    )
    return ax


def _plot_snr_insets(panel, scores, map_data, coords, style):
    """Place Overall maps above, or to the right of, aligned participant plots."""
    width = style["width_mm"]
    right_column = style.get("snr_layout") == "overall-right"
    extra = style.get("inset_extra_height_mm", 28)
    height = style["row_height_mm"] + extra
    ax = _plot_snr_violin(panel, scores, style, extra_height_mm=extra)
    original_upper = ax.get_ylim()[1]
    expanded_upper = (
        original_upper * (style["plot_height_mm"] + extra) / style["plot_height_mm"]
    )
    ax.set_ylim(0, expanded_upper)
    # The original SNR scale and its physical height are retained. The inset
    # space carries no SNR ticks and cannot be mistaken for additional values.
    ax.spines["left"].set_bounds(0, original_upper)
    _modality_legend(
        ax,
        style,
        loc="upper right" if right_column else "upper left",
        bbox_to_anchor=(0.99, 0.99) if right_column else (0.015, 0.94),
    )
    head = style.get("inset_head_size_mm", 28)
    right = style["plot_right_mm"]
    if right_column:
        starts = [style.get("inset_left_mm", 255)] * 2
        center = style["plot_bottom_mm"] + style["plot_height_mm"] / 2
        gap = style.get("inset_vertical_gap_mm", 9)
        map_bottoms = [center + gap / 2, center - gap / 2 - head]
    else:
        starts = [right - 104, right - 51]
        map_bottoms = [
            style["plot_bottom_mm"] + 43 / original_upper * style["plot_height_mm"]
        ] * 2
    cmap = _topomap_cmap(style)
    limits_record = {}
    extents = []
    for mod, left, map_bottom in zip(["MEG", "EEG"], starts, map_bottoms, strict=True):
        ref = coords.loc[coords.modality.eq(mod)].set_index("sensor").sort_index()
        values = (
            map_data.loc[
                map_data.modality.eq(mod)
                & map_data.window_id.eq(len(style["windows_ms"]) + 1)
            ]
            .set_index("sensor")
            .sort_index()
        )
        assert list(values.index) == list(ref.index)
        # Keep the color scales of the time-window view for a fair layout comparison.
        all_values = map_data.loc[map_data.modality.eq(mod), "mean_snr_db"]
        limits = (float(all_values.min()), float(all_values.max()))
        limits_record[mod] = limits
        topo = panel.add_axes(
            [left / width, map_bottom / height, head / width, head / height]
        )
        topo.set_gid(f"snr-overall-inset-{mod.lower()}")
        image, contour = _plot_snr_topomap(
            topo, values.mean_snr_db.to_numpy(), ref, cmap, limits, style
        )
        assert contour is None
        topo.set(xlim=HEAD_LIMITS, ylim=HEAD_LIMITS)
        for line in topo.lines:
            line.set(color="black", linewidth=HEAD_LINEWIDTH)
        label = panel.text(
            (left + head / 2) / width,
            (map_bottom + head + 1.2) / height,
            mod,
            ha="center",
            va="bottom",
            fontsize=style["typography"]["legend"],
        )
        label.set_gid(f"snr-inset-label-{mod.lower()}")
        cax = panel.add_axes(
            [
                (left + head + 2) / width,
                (map_bottom + head * 0.1) / height,
                1.8 / width,
                head * 0.8 / height,
            ]
        )
        cax.set_gid(f"snr-overall-colorbar-{mod.lower()}")
        bar = panel.colorbar(image, cax=cax)
        ticks = np.linspace(*limits, 3)
        bar.set_ticks(ticks, labels=[f"{value:.1f}" for value in ticks])
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=style["typography"]["tick"], length=2, pad=2)
        extents.append((topo, cax, label))
    panel.canvas.draw()
    renderer = panel.canvas.get_renderer()
    if right_column:
        clearance = min(topo.bbox.x0 for topo, _, _ in extents) - ax.bbox.x1
    else:
        highest_data_y = ax.transData.transform((0, scores.snr_db.max()))[1]
        clearance = min(topo.bbox.y0 for topo, _, _ in extents) - highest_data_y
    assert clearance * 25.4 / panel.dpi > 1, clearance
    for topo, bar, label in extents:
        for item in [topo, bar, label]:
            box = item.get_window_extent(renderer)
            assert panel.bbox.contains(box.x0, box.y0)
            assert panel.bbox.contains(box.x1, box.y1)
    return (
        ax,
        limits_record,
        {
            "inset_clearance_right_of_participant_axes_mm"
            if right_column
            else "inset_clearance_above_maximum_mm": clearance * 25.4 / panel.dpi,
            "snr_units_per_mm": original_upper / style["plot_height_mm"],
            "maximum_sensor_snr_db": float(scores.snr_db.max()),
            "displayed_map_window_ms": [0, 2000],
        },
    )


def _plot_snr_regions(panel, scores, map_data, coords, style):
    TARGETS = _targets(style)
    WIDTH, HEIGHT = style["width_mm"], style["row_height_mm"]
    SIZES = style["typography"]
    WINDOWS_MS = [tuple(window) for window in style["windows_ms"]]
    N_WINDOWS = len(WINDOWS_MS)
    OVERALL_LABEL = "–".join(str(value) for value in style["overall_ms"])
    WINDOW_LABELS = [OVERALL_LABEL] + [f"{start}–{end}" for start, end in WINDOWS_MS]
    WINDOW_ORDER = [N_WINDOWS + 1] + list(range(1, N_WINDOWS + 1))
    CMAP = style["cmap"]
    cmap = _topomap_cmap(style)
    limits_record = {
        mod: (float(rows.mean_snr_db.min()), float(rows.mean_snr_db.max()))
        for mod, rows in map_data.groupby("modality")
    }
    gap = style["layout"]["panel_gap_mm"]
    violin_panel, map_panel = panel.subfigures(2, 1, hspace=gap / HEIGHT)
    violin_panel.set_gid("snr-distributions")
    map_panel.set_gid("snr-topomaps")
    ax = _plot_snr_violin(violin_panel, scores, style)
    plot_left, plot_right = TARGETS["participant_axis_bounds_mm"]

    # The complete topomap grid receives its own full-height row.
    fig = map_panel
    left_mm = plot_left + style.get("map_left_padding_mm", 14)
    overall_gap = 4
    column_width = (plot_right - left_mm - overall_gap) / len(WINDOW_LABELS)
    head_size = style["head_size_mm"]
    maps = []
    row_outlines = []
    row_centers = []
    for row, mod in enumerate(["MEG", "EEG"]):
        available = coords.loc[coords.modality.eq(mod)]
        ref = (
            available.loc[
                available.participant.eq(sorted(available.participant.unique())[0])
            ]
            .set_index("sensor")
            .sort_index()
        )
        y = style["head_top_mm"] - style["head_row_stride_mm"] * row - head_size
        row_centers.append(y + head_size / 2)
        limits = limits_record[mod]
        for col, label in enumerate(WINDOW_LABELS):
            values = (
                map_data.loc[
                    map_data.modality.eq(mod) & map_data.window_id.eq(WINDOW_ORDER[col])
                ]
                .set_index("sensor")
                .sort_index()
            )
            assert list(values.index) == list(ref.index)
            data = values.mean_snr_db.to_numpy()
            x = left_mm + column_width * col + (column_width - head_size) / 2
            if col > 0:
                x += overall_gap
            topo = fig.add_axes(
                [x / WIDTH, y / HEIGHT, head_size / WIDTH, head_size / HEIGHT]
            )
            im, contour = _plot_snr_topomap(topo, data, ref, cmap, limits, style)
            assert contour is None
            assert im.get_cmap().name == CMAP
            assert tuple(im.get_clim()) == limits
            maps.append((mod, im))
            topo.set(xlim=HEAD_LIMITS, ylim=HEAD_LIMITS)
            for line in topo.lines:
                line.set(color="black", linewidth=HEAD_LINEWIDTH)
            if col == 0:
                row_outlines.append((mod, topo))
        # Shared colorbar at the left, with its numeric ticks aligned to the
        # participant panels' y ticks and its height centered on each map row.
        bar_height = head_size * 0.8
        cax = fig.add_axes(
            [
                plot_left / WIDTH,
                (y + (head_size - bar_height) / 2) / HEIGHT,
                style.get("map_colorbar_width_mm", 2.2) / WIDTH,
                bar_height / HEIGHT,
            ]
        )
        bar = fig.colorbar(im, cax=cax, orientation="vertical")
        cax.set_gid(f"snr-colorbar-{mod.lower()}")
        bar.ax.yaxis.set_ticks_position("left")
        ticks = np.linspace(*limits, 3)
        bar.set_ticks(ticks, labels=[f"{v:.1f}" for v in ticks])
        bar.outline.set_visible(False)
        bar.ax.tick_params(
            labelsize=SIZES["tick"],
            length=2,
            pad=style["layout"]["y_tick_gap_mm"] * 72 / 25.4 - 2,
        )
    # One categorical coordinate system includes the full window and both modalities.
    # Its left/right bounds and axis-title centers match the participant plot.
    axis_y = style["time_axis_y_mm"]
    time_left_mm = left_mm + column_width + overall_gap
    column_centers = [left_mm + column_width / 2] + [
        time_left_mm + (col + 0.5) * column_width for col in range(N_WINDOWS)
    ]
    axis_top = sum(row_centers) - axis_y
    time_ax = fig.add_axes(
        [
            plot_left / WIDTH,
            axis_y / HEIGHT,
            (plot_right - plot_left) / WIDTH,
            (axis_top - axis_y) / HEIGHT,
        ],
        facecolor="none",
    )
    time_ax.set_xlim(plot_left, plot_right)
    time_ax.set_ylim(axis_y, axis_top)
    time_ax.set_yticks([])
    label_mode = style.get("map_label_mode", "vertical")
    if label_mode != "combined":
        for modality, center in zip(["MEG", "EEG"], row_centers, strict=True):
            label = fig.text(
                (plot_left + style.get("map_modality_padding_mm", 9)) / WIDTH,
                (
                    center + head_size / 2 + 0.5
                    if style.get("map_modality_at_top")
                    else center
                )
                / HEIGHT,
                modality,
                rotation=0 if label_mode == "horizontal" else 90,
                ha="center",
                va="center",
                fontsize=SIZES["tick"],
            )
            label.set_gid(f"snr-modality-row-{modality.lower()}")
    for side in ["left", "right", "top"]:
        time_ax.spines[side].set_visible(False)
    time_ax.spines["bottom"].set_visible(False)
    time_ax.set_xticks(column_centers, WINDOW_LABELS)
    time_ax.tick_params(
        axis="x",
        labelsize=SIZES["tick"],
        length=2.5,
        pad=6,
        direction="out",
        bottom=True,
        top=False,
    )
    time_ax.set_xlabel("Time window (ms)", fontsize=SIZES["axis"], labelpad=7)
    time_ax.xaxis.label.set_gid("snr-time-axis-label")
    if label_mode == "combined":
        for modality, center in zip(["MEG", "EEG"], row_centers, strict=True):
            _place_y_title(
                fig,
                center,
                TARGETS,
                SIZES,
                text=f"{modality} SNR\n(dB)",
                gid=f"snr-map-y-title-{modality.lower()}",
            )
    else:
        _place_y_title(fig, np.mean(row_centers), TARGETS, SIZES)
    # The baseline spans the same width as the participant axes.
    # Omitted time spans use the shared three-dash continuation.
    gap_centers = [
        (column_centers[index + 1] + column_centers[index + 2]) / 2
        for index in range(N_WINDOWS - 1)
        if WINDOWS_MS[index][1] != WINDOWS_MS[index + 1][0]
    ]
    overall_center, first_window_center = column_centers[:2]
    separator_x = (overall_center + first_window_center) / 2
    # Overall keeps a separate short baseline; the same small gap separates
    # its heads and its baseline from the selected time windows.
    axis_segments = [(left_mm, separator_x - overall_gap / 2)]
    start = separator_x + overall_gap / 2
    axis_line_width = ax.spines["bottom"].get_linewidth()
    dash_length, dash_gap = ellipsis_dimensions(style, 1)
    for center in gap_centers:
        left, right, _ = ellipsis_geometry(center, dash_length, dash_gap)
        axis_segments.append((start, left))
        start = right
    axis_segments.append((start, plot_right))
    axis_lines = []
    axis_transform = time_ax.get_xaxis_transform()
    for index, (start, end) in enumerate(axis_segments):
        axis_lines.extend(
            time_ax.plot(
                [start, end],
                [0, 0],
                transform=axis_transform,
                color="black",
                linewidth=axis_line_width,
                clip_on=False,
                solid_capstyle="butt",
                gid=f"snr-time-axis-segment-{index}",
            )
        )
    for index, center in enumerate(gap_centers):
        _, _, spans = ellipsis_geometry(center, dash_length, dash_gap)
        for segment, (x0, x1) in enumerate(spans):
            time_ax.plot(
                [x0, x1],
                [0, 0],
                transform=axis_transform,
                linewidth=axis_line_width,
                solid_capstyle="butt",
                color="black",
                clip_on=False,
                gid=f"snr-axis-break-{index}-{segment}",
            )
    overall_text = time_ax.get_xticklabels()[0]
    overall_text.set_gid("snr-overall-label")
    # Two independent short separators, each exactly as tall as its head
    # outline (including the nose), derived from the plotted geometry.
    divider_positions = {}
    for mod, topo in row_outlines:
        outline_y = (
            topo._had_sensor_rim[:, 1]
            if style.get("topomap_extent") == "sensors"
            else np.concatenate(
                [np.asarray(line.get_ydata(), dtype=float) for line in topo.lines]
            )
        )
        outline_y = outline_y[np.isfinite(outline_y)]
        endpoints = topo.transData.transform(
            [[0, float(outline_y.min())], [0, float(outline_y.max())]]
        )
        fig_y = fig.transSubfigure.inverted().transform(endpoints)[:, 1]
        divider_positions[mod] = fig_y.tolist()
        fig.add_artist(
            Line2D(
                [separator_x / WIDTH] * 2,
                fig_y,
                transform=fig.transSubfigure,
                color="black",
                linewidth=0.8,
            )
        )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    time_labels = time_ax.get_xticklabels()
    assert (
        abs(
            overall_text.get_window_extent(renderer).y0
            - time_labels[1].get_window_extent(renderer).y0
        )
        < 0.5
    )
    for first, second in zip(time_labels, time_labels[1:]):
        a = first.get_window_extent(renderer)
        b = second.get_window_extent(renderer)
        assert b.x0 - a.x1 > 4, (first.get_text(), second.get_text(), b.x0 - a.x1)
    for center in column_centers:
        tick_x = time_ax.transData.transform((center, 0))[0]
        map_x = fig.transSubfigure.transform((center / WIDTH, 0))[0]
        assert abs(tick_x - map_x) < 1e-6
    assert axis_segments[0][0] == left_mm and axis_segments[-1][1] == plot_right
    assert len(gap_centers) == sum(
        first[1] != second[0] for first, second in zip(WINDOWS_MS, WINDOWS_MS[1:])
    )
    assert time_labels[0].get_text() == OVERALL_LABEL
    participant_axis = violin_panel.axes[0]
    np.testing.assert_allclose(
        [time_ax.bbox.x0, time_ax.bbox.x1],
        [participant_axis.bbox.x0, participant_axis.bbox.x1],
        atol=1e-6,
        rtol=0,
    )
    participant_xlabel = participant_axis.child_axes[0].xaxis.label.get_window_extent(
        renderer
    )
    map_xlabel = time_ax.xaxis.label.get_window_extent(renderer)
    assert (
        abs(
            (
                participant_xlabel.x0
                + participant_xlabel.x1
                - map_xlabel.x0
                - map_xlabel.x1
            )
            / 2
        )
        < 0.5
    )
    # Break edges lie between real ticks and have no vertical end caps.
    for edge in [
        edge
        for first, second in zip(axis_segments, axis_segments[1:])
        for edge in (first[1], second[0])
    ]:
        assert not np.isclose(edge, column_centers).any()
    assert len(axis_lines) == len(gap_centers) + 2
    assert all(not (start <= separator_x <= end) for start, end in axis_segments)
    assert len(maps) == 2 * (N_WINDOWS + 1)
    for mod, image in maps:
        assert tuple(image.get_clim()) == limits_record[mod]
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text():
            box = t.get_window_extent(renderer)
            if box.width and box.height:
                assert (
                    box.x0 >= fig.bbox.x0 - 1
                    and box.y0 >= fig.bbox.y0 - 1
                    and box.x1 <= fig.bbox.x1 + 1
                    and box.y1 <= fig.bbox.y1 + 1
                ), (
                    t.get_text(),
                    [
                        value * 25.4 / fig.dpi
                        for value in [box.x0, box.y0, box.x1, box.y1]
                    ],
                )

    return violin_panel, map_panel, limits_record


def render_quality(_config, generated, *, style, source_dir=None):
    """Produce the native vector source consumed by the shared FigureFirst template."""
    directory = Path(source_dir) if source_dir is not None else QUALITY_DATA
    accuracy, head, scores, maps, coords, metadata = _load_tables(directory, style)
    generated.mkdir(parents=True, exist_ok=True)
    accuracy_plot = import_module("scripts.step-4b_basic-accuracy")
    motion_plot = import_module("scripts.step-4a_basic-head")
    _register_font(style, generated / "font-cache")
    sizes = style["typography"]
    rc = {
        "font.family": style["font"],
        "font.size": sizes["body"],
        "axes.labelsize": sizes["axis"],
        "xtick.labelsize": sizes["tick"],
        "ytick.labelsize": sizes["tick"],
        "axes.linewidth": 0.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    }
    row = style["row_height_mm"]
    gap = style["layout"]["panel_gap_mm"]
    inset_layout = style.get("snr_layout") in {"overall-inset", "overall-right"}
    c_height = (
        row + style.get("inset_extra_height_mm", 28) if inset_layout else 2 * row + gap
    )
    height = 2 * row + c_height
    layout_checks = {}
    with mpl.rc_context(rc):
        figure = plt.figure(
            figsize=(style["width_mm"] / 25.4, height / 25.4), dpi=300, layout="none"
        )
        a, b, c = figure.subfigures(3, 1, height_ratios=[row, row, c_height], hspace=0)
        meg = set(scores.loc[scores.modality.eq("MEG"), "subject"])
        eeg = set(scores.loc[scores.modality.eq("EEG"), "subject"])
        labels = single_modality_labels(meg, eeg)
        accuracy_plot.plot_accuracy_violin_box(
            accuracy, panel=a, modality_labels=labels, show_xlabel=False
        )
        dummy = SimpleNamespace(
            head_motion=head, sensor_data=pd.DataFrame({"subjects": sorted(meg)})
        )
        motion_plot.plot_head_motion(
            dummy,
            panel=b,
            recorded_subjects=meg,
            modality_labels=labels,
            show_xlabel=True,
        )
        b.axes[0].child_axes[0].set_xlabel(
            "Participants", fontsize=sizes["axis"], labelpad=7
        )
        for area in (a, b):
            area.axes[0].set_position(
                [
                    style["plot_left_mm"] / style["width_mm"],
                    style["plot_bottom_mm"] / row,
                    (style["plot_right_mm"] - style["plot_left_mm"])
                    / style["width_mm"],
                    style["plot_height_mm"] / row,
                ]
            )
        _modality_legend(
            a.axes[0],
            style,
            loc="lower right",
            bbox_to_anchor=(1, style["legend_axis_gap_mm"] / style["plot_height_mm"]),
        )
        if inset_layout:
            snr_ax, limits, layout_checks = _plot_snr_insets(
                c, scores, maps, coords, style
            )
            regions = [a, b, c]
            expected_heights = [row, row, c_height]
            participant_axes = [a.axes[0], b.axes[0], snr_ax]
        else:
            violin_panel, map_panel, limits = _plot_snr_regions(
                c, scores, maps, coords, style
            )
            regions = [a, b, violin_panel, map_panel]
            expected_heights = [row] * 4
            participant_axes = [a.axes[0], b.axes[0], violin_panel.axes[0]]
        figure.canvas.draw()
        actual = [area.bbox.height / figure.dpi * 25.4 for area in regions]
        np.testing.assert_allclose(actual, expected_heights, atol=0.02, rtol=0)
        participant_x = [
            axis.transData.transform([(subject, 0) for subject in range(1, 32)])[:, 0]
            for axis in participant_axes
        ]
        np.testing.assert_allclose(
            participant_x, [participant_x[0]] * 3, atol=1e-6, rtol=0
        )
        layout_checks["participant_x_alignment_max_error_mm"] = float(
            np.ptp(participant_x, axis=0).max() * 25.4 / figure.dpi
        )
        legend_boxes = [
            axis.get_legend().get_window_extent(figure.canvas.get_renderer())
            for axis in (participant_axes[0], participant_axes[2])
        ]
        legend_widths = [box.width * 25.4 / figure.dpi for box in legend_boxes]
        np.testing.assert_allclose(legend_widths, [legend_widths[0]] * 2, atol=0.02)
        legend_axis_gap = (
            (legend_boxes[0].y0 - participant_axes[0].bbox.y0) * 25.4 / figure.dpi
        )
        np.testing.assert_allclose(
            legend_axis_gap, style["legend_axis_gap_mm"], atol=0.02
        )
        layout_checks.update(
            modality_legend_width_mm=legend_widths,
            accuracy_legend_axis_gap_mm=float(legend_axis_gap),
        )
        # Text roles also cover labels that are outside a matplotlib Axis object.
        path = generated / QUALITY_SOURCE
        figure.savefig(path, transparent=True, bbox_inches=figure.bbox_inches)
        tree = ET.parse(str(path))
        root = tree.getroot()
        ns = "{http://www.w3.org/2000/svg}"
        for group in root.iter(ns + "g"):
            role = (
                "tick"
                if group.get("id") == "snr-overall-label"
                or group.get("id", "").startswith("snr-modality-row-")
                else "axis"
                if group.get("id", "").startswith("snr-map-y-title")
                else "legend"
                if group.get("id", "").startswith("snr-inset-label-")
                or group.get("id") == "snr-colorbar-unit"
                else None
            )
            if role:
                for text in group.iter(ns + "text"):
                    text.set("data-text-role", role)
        # Matplotlib defines shared tick markers inside their first axes.
        # Keep these definitions when selecting a different figure or panel.
        for defs in list(root.iter(ns + "defs")):
            if defs.getparent() is not root:
                root.insert(0, defs)
        tree.write(str(path), xml_declaration=True, encoding="utf-8")
        plt.close(figure)
    (generated / "quality-source.json").write_text(
        json.dumps(
            {
                "source_dir": "recomputed from shared data"
                if directory == generated / "quality-data"
                else str(directory.resolve()),
                "inputs_sha256": metadata["inputs"],
                "internal_row_height_mm": actual,
                "snr_layout": style.get("snr_layout", "time-windows"),
                "layout_checks": layout_checks,
                "snr_map_limits": limits,
                "shared_style": style,
                "method": metadata["method"],
            },
            indent=2,
        )
        + "\n"
    )
