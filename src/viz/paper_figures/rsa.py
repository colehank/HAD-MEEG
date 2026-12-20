"""Figure 8 – Correlation-based dissimilarities and 250 Hz fusion time courses."""

import base64
import csv
from collections import defaultdict
from io import BytesIO
from math import sqrt

import matplotlib as mpl
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from src.config import RESOURCES_ROOT
from src.rsa.fusion import RDM_FILE, SAMPLE_MS
from src.rsa.pre import RDM_LIMITS, RDM_TIMES_MS, example_indices

from .ellipsis import draw_ellipsis, ellipsis_dimensions, ellipsis_geometry
from .svg import ASSETS, XLINK, canvas, element, image, panel_letter, path, text

EARLY = "#5e9dc3"
LATERAL = "#f5a64c"
# A square rotated by 45 degrees spans the height of one time-course plot.
TRACE_HEIGHT = 83
RDM_SIDE = TRACE_HEIGHT / sqrt(2)
RSA = {
    "line_width": 1.3,
    "axis_width": 0.8,
    "label_size": 8.4,
    "time_label_offset": 22,
    "time_limits": (-100, 2000),
    "correlation_limits": (-0.04, 0.16),
}


def draw_hemispheres(group, left, top):
    """Place the four native hemispheres at one scale with their occipital poles inwards."""
    assets = ASSETS / "fig8"
    views = ("lateral", "medial")
    sizes = {}
    for view in views:
        for side in ("left", "right"):
            key = f"{view}-{side}"
            with Image.open(assets / f"brain-{key}.png") as im:
                sizes[key] = im.size
    # Position the opposing ventral contours, allowing their transparent
    # corners to overlap. All lengths here are in the same SVG coordinates.
    half_width, gutter, row_pitch = 68.1, 1.9, 41.5
    scale = half_width / max(w for w, _ in sizes.values())
    cx = left + half_width + gutter / 2
    cy = (
        top + scale * max(sizes[f"lateral-{side}"][1] for side in ("left", "right")) / 2
    )
    for key, (w, h) in sizes.items():
        x = cx - gutter / 2 - w * scale if key.endswith("left") else cx + gutter / 2
        y = cy + (row_pitch if key.startswith("medial") else 0) - h * scale / 2
        image(group, assets / f"brain-{key}.png", x, y, w * scale, h * scale, id=key)


def draw_rois(fig):
    group = element(fig, "g", id="roi-reference")
    panel_letter(group, 7, 20, "a")
    top, right = 34, 301
    draw_hemispheres(group, 22, top)
    gap = 11
    left = right - 2 * RDM_SIDE - gap
    with np.load(RESOURCES_ROOT / "fmri-rdms.npz") as fmri:
        matrices = {roi: fmri[roi] for roi in ("EV", "LS")}
    for name, roi, color, x in (
        ("Early", "EV", EARLY, left),
        ("Lateral", "LS", LATERAL, right - RDM_SIDE),
    ):
        # The first row is transparent because we omit the main diagonal.
        y = top - RDM_SIDE / len(matrices[roi])
        rdm_texture(group, matrices[roi], x, y, RDM_SIDE, key=f"{name.lower()}-rdm")
        center = x + 0.754 * RDM_SIDE
        element(
            group,
            "rect",
            x=center - 13.7,
            y=top + 5.8,
            width=27.4,
            height=6.3,
            fill=color,
        )
        text(
            group,
            center,
            top + 20.65,
            name,
            RSA["label_size"],
            anchor="middle",
            role="plot_label",
        )
    gradient = element(element(group, "defs"), "linearGradient", id="rdm-colors")
    for index, color in enumerate(
        (
            "#053061",
            "#2166ac",
            "#4393c3",
            "#92c5de",
            "#d1e5f0",
            "#f7f7f7",
            "#fddbc7",
            "#f4a582",
            "#d6604d",
            "#b2182b",
            "#67001f",
        )
    ):
        element(gradient, "stop", offset=index / 10, stop_color=color)
    legend = element(group, "g", id="rdm-legend")
    # Account for the wider minus sign at the low end of the bar.
    element(
        legend,
        "rect",
        x=left + 11.6,
        y=100.95,
        width=right - left - 17.2,
        height=4.25,
        fill="url(#rdm-colors)",
    )
    for x, limit in zip((left + 4.7, right - 1.8), RDM_LIMITS, strict=True):
        label = str(limit).replace("-", "−")
        text(legend, x, 106.3, label, 7.5, anchor="middle", role="tick")
    text(
        legend,
        (left + right) / 2,
        117.45,
        "Dissimilarity",
        RSA["label_size"],
        anchor="middle",
        role="axis",
    )


def rdm_axis_path(left, right, y):
    """The example times share one unbroken axis between two ellipses."""
    return f"M{left.get('data-right')},{y} H{right.get('data-left')}"


def rdm_texture(parent, matrix, x, y, side, *, key=None, clip=None):
    """Draw fMRI and M/EEG with the same negative-Pearson scale."""
    if matrix.shape != (180, 180):
        raise ValueError("Expected 180 action categories.")
    lower = np.tri(len(matrix), k=-1, dtype=bool)
    values = matrix[lower]
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 1 + 1e-12:
        raise ValueError("Expected finite off-diagonal −r values in [−1, 1].")
    rgba = mpl.colormaps["RdBu_r"](
        mpl.colors.Normalize(*RDM_LIMITS)(matrix), bytes=True
    )
    rgba[~lower] = (255, 255, 255, 0)
    # Six texture pixels per category, without a border, for every modality.
    pixels = matrix.shape[0] * 6
    cells = Image.fromarray(rgba).resize((pixels, pixels), Image.Resampling.NEAREST)
    data = BytesIO()
    cells.save(data, format="PNG")
    node = element(
        parent, "image", x=x, y=y, width=side, height=side, preserveAspectRatio="none"
    )
    if clip:
        node.set("clip-path", clip)
    if key:
        node.set("id", key)
    node.set(
        f"{{{XLINK}}}href",
        "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii"),
    )


def load_inputs(table):
    """Keep example matrices and full curves from the same 250 Hz analysis."""
    groups = load_curves(table)
    indices = example_indices(SAMPLE_MS / 1000)
    samples = SAMPLE_MS[indices]
    with (
        np.load(table.with_name(RDM_FILE)) as archive,
        np.load(RESOURCES_ROOT / "fmri-rdms.npz") as fmri,
    ):
        if (
            int(archive["sampling_hz"]) != 250
            or tuple(archive["target_times_ms"]) != RDM_TIMES_MS
            or not np.array_equal(archive["times_ms"], samples)
        ):
            raise ValueError(
                "Archived RDM times do not match the nearest 250 Hz samples."
            )
        matrices = {modality: archive[modality] for modality in ("meg", "eeg")}
        if not np.array_equal(archive["class_order"], fmri["order"]):
            raise ValueError("Category order differs between M/EEG and fMRI.")
        if str(archive["meg_source_condition"]) != "run01_no_group_mapping":
            raise ValueError(
                "Figure 8 requires MEG without between-participant mapping."
            )
        tri = np.tril_indices(len(fmri["order"]), -1)
        for (modality, roi), curve in groups.items():
            for matrix, i in zip(matrices[modality], indices, strict=True):
                rho = spearmanr(matrix[tri], fmri[roi][tri]).statistic
                if not np.isclose(rho, curve[i][1], atol=1e-10, rtol=0):
                    raise ValueError(
                        f"Inconsistent {modality} RDM and {roi} curve at {SAMPLE_MS[i]} ms."
                    )
    return matrices, groups, samples


def draw_rdm_examples(fig, style, matrices, samples):
    group = element(fig, "g", id="example-rdms")
    axis_y = 257
    length, gap = ellipsis_dimensions(style, style["width_mm"] / 650)
    _, _, spans = ellipsis_geometry(0, length, gap)
    # Keep the marks inside the outer diamond edges when changing dash length.
    first, pitch, half = 60, 99, TRACE_HEIGHT / 2
    last = first + (len(RDM_TIMES_MS) - 1) * pitch
    omitted = (
        first - half - 3.75 - spans[0][0],
        last + half + 3.75 - spans[-1][1],
    )
    panel_letter(group, 7, 156, "b")
    for number, time in enumerate(RDM_TIMES_MS):
        example = element(
            group,
            "g",
            id=f"rdm-example-{number + 1}",
            data_target_ms=time,
            data_sample_ms=int(samples[number]),
        )
        x = first + pitch * number
        y = axis_y - half
        side = RDM_SIDE
        square = element(
            example, "g", id=f"rdm-{time}ms", transform=f"translate({x} {y}) rotate(45)"
        )
        defs = element(square, "defs")
        k = side / 2
        clip = element(defs, "clipPath", id=f"triangle-{time}")
        element(clip, "polygon", points=f"{-k},{-k} {-k},{k} {k},{k}")
        for modality, angle in (("meg", 0), ("eeg", 180)):
            part = element(
                square, "g", transform=f"rotate({angle})", id=f"rdm-{time}-{modality}"
            )
            rdm_texture(
                part,
                matrices[modality][number],
                -k,
                -k,
                side,
                clip=f"url(#triangle-{time})",
            )
        text(
            example,
            x,
            axis_y + 11,
            str(time),
            RSA["label_size"],
            anchor="middle",
            role="tick",
            id=f"rdm-time-label-{number + 1}",
        )
        path(example, f"M{x},{axis_y} v3.5", width=RSA["axis_width"])
    ends = [
        draw_ellipsis(
            group,
            x,
            axis_y,
            length,
            gap,
            width=RSA["axis_width"],
            key=f"rdm-ellipsis-{number}",
        )
        for number, x in enumerate(omitted)
    ]
    path(
        group,
        rdm_axis_path(*ends, axis_y),
        width=RSA["axis_width"],
        id="rdm-example-x-axis",
        data_axis_y=axis_y,
        linecap="butt",
    )
    text(
        group,
        159,
        axis_y + RSA["time_label_offset"],
        "Time (ms)",
        RSA["label_size"],
        anchor="middle",
        role="axis",
        id="rdm-time-axis-label",
    )
    text(
        group,
        30,
        axis_y - 8,
        "MEG",
        RSA["label_size"],
        anchor="middle",
        role="plot_label",
    )
    text(
        group,
        90,
        axis_y - 8,
        "EEG",
        RSA["label_size"],
        anchor="middle",
        role="plot_label",
    )


def load_curves(table):
    groups = defaultdict(list)
    with table.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (
                row["sensors"] == "all"
                and row["roi"] in {"EV", "LS"}
                and row["modality"] in {"meg", "eeg"}
            ):
                groups[row["modality"], row["roi"]].append(
                    tuple(float(row[key]) for key in ("ms", "rho", "lo", "hi"))
                )
    for key in (("meg", "EV"), ("meg", "LS"), ("eeg", "EV"), ("eeg", "LS")):
        group = sorted(groups[key])
        if not np.array_equal([row[0] for row in group], SAMPLE_MS):
            raise ValueError(f"Missing archived 250 Hz RSA values for {key}.")
        if not np.isfinite(group).all() or any(lo > hi for _, _, lo, hi in group):
            raise ValueError(f"Invalid 250 Hz RSA values for {key}.")
        groups[key] = group
    return groups


def draw_curves(fig, groups, style):
    curves = element(fig, "g", id="rsa")
    panel_letter(curves, 327, 20, "c")
    min_t, max_t = RSA["time_limits"]
    min_r, max_r = RSA["correlation_limits"]
    axis, left, right = RSA["axis_width"], 350, 641
    units_per_mm = float(fig.get("viewBox").split()[2]) / style["width_mm"]
    tick_x = left - style["layout"]["y_tick_gap_mm"] * units_per_mm
    label_x = left - style["layout"]["y_label_gap_mm"] * units_per_mm
    tick_rise = (
        0.36
        * style["typography"]["tick"]
        * style["text_scale"]
        * 25.4
        / 72
        * units_per_mm
    )
    for modality, top in (("meg", 35), ("eeg", 155)):
        bottom = top + TRACE_HEIGHT
        group = element(curves, "g", id=f"rsa-{modality}")

        def x(time):
            return left + (right - left) * (time - min_t) / (max_t - min_t)

        def y(value):
            return bottom - (bottom - top) * (value - min_r) / (max_r - min_r)

        def pairs(rows, col):
            return " ".join(f"{x(row[0]):.4f},{y(row[col]):.4f}" for row in rows)

        clip = element(element(group, "defs"), "clipPath", id=f"trace-clip-{modality}")
        element(clip, "rect", x=left, y=top, width=right - left, height=bottom - top)
        trace = element(group, "g", clip_path=f"url(#trace-clip-{modality})")
        path(trace, f"M{left},{y(0)} H{right}", width=0.65, stroke_dasharray="2 2")
        for key, tint in (("EV", EARLY), ("LS", LATERAL)):
            rows = groups[modality, key]
            element(
                trace,
                "polygon",
                points=f"{pairs(rows, 2)} {pairs(reversed(rows), 3)}",
                fill=tint,
                fill_opacity=0.19,
            )
            element(
                trace,
                "polyline",
                points=pairs(rows, 1),
                stroke=tint,
                stroke_width=RSA["line_width"],
                stroke_linejoin="round",
                fill="none",
            )
        text(
            group,
            left + 9,
            top + 11,
            modality.upper(),
            RSA["label_size"],
            role="plot_label",
        )
        path(group, f"M{left},{top} V{bottom}", width=axis, id=f"rsa-{modality}-y-axis")
        for tick in (0, 0.08, 0.16):
            at = y(tick)
            path(group, f"M{left - 4},{at} h4", width=axis)
            text(
                group,
                tick_x,
                at + tick_rise,
                f"{tick:.2f}",
                7.7,
                anchor="end",
                role="tick",
            )
        mid_y = (top + bottom) / 2
        text(
            group,
            label_x,
            mid_y,
            "Spearman r",
            RSA["label_size"],
            anchor="middle",
            transform=f"rotate(-90 {label_x:.8g} {mid_y})",
            role="axis",
        )
        if modality == "eeg":
            path(group, f"M{left},{bottom} H{right}", width=axis, id="rsa-eeg-x-axis")
            for time in range(0, 2001, 250):
                at = x(time)
                path(group, f"M{at},{bottom} v3.5", width=axis)
                text(
                    group,
                    at,
                    bottom + 11,
                    str(time),
                    7.7,
                    anchor="middle" if time != max_t else "end",
                    role="tick",
                )
            text(
                group,
                (left + right) / 2,
                bottom + RSA["time_label_offset"],
                "Time (ms)",
                RSA["label_size"],
                anchor="middle",
                role="axis",
            )


def build_rsa(style, table):
    fig = canvas(650, 304, style["width_mm"], style["font"])
    draw_rois(fig)
    matrices, groups, samples = load_inputs(table)
    draw_rdm_examples(fig, style, matrices, samples)
    draw_curves(fig, groups, style)
    return fig
