"""Figure 7 – ROI and RDM assets with vector time courses from the archived values."""

import csv
from collections import defaultdict
from math import sqrt

from .svg import ASSETS, canvas, element, image, panel_letter, path, text

EARLY = "#5e9dc3"
LATERAL = "#f5a64c"
RSA = {
    "line_width": 1.3,
    "axis_width": 0.8,
    "label_size": 8.4,
    "time_label_offset": 22,
    "time_limits": (-100, 2000),
    "correlation_limits": (-0.04, 0.12),
}


def draw_rois(fig):
    group = element(fig, "g", id="roi-reference")
    panel_letter(group, 7, 20, "a")
    assets = ASSETS / "fig7"
    brain_width = 55
    for view, y, h in (("lateral", 30, 38), ("medial", 70, 38), ("ventral", 111, 25)):
        for side, x in (("left", 22), ("right", 78)):
            orientation = (
                {"transform": f"rotate(180 {x + brain_width / 2} {y + h / 2})"}
                if (view, side) == ("ventral", "left")
                else {}
            )
            image(
                group,
                assets / f"brain-{view}-{side}.png",
                x,
                y,
                brain_width,
                h,
                id=f"{view}-{side}",
                **orientation,
            )
    for name, color, x in (("Early", EARLY, 154), ("Lateral", LATERAL, 229)):
        image(
            group,
            assets / f"rdm-{name.lower()}.png",
            x,
            34,
            68,
            68,
            id=f"{name.lower()}-rdm",
        )
        element(group, "rect", x=x + 40, y=42, width=25, height=7, fill=color)
        text(
            group,
            x + 52.5,
            58,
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
    element(group, "rect", x=155, y=120, width=140, height=4, fill="url(#rdm-colors)")
    for x, label in ((149, "−1"), (301, "1")):
        text(group, x, 125, label, 7.5, anchor="middle", role="tick")
    text(
        group,
        225,
        137,
        "Dissimilarity",
        RSA["label_size"],
        anchor="middle",
        role="axis",
    )


def draw_rdm_examples(fig):
    group = element(fig, "g", id="example-rdms")
    assets = ASSETS / "fig7"
    panel_letter(group, 7, 156, "b")
    for number, time in enumerate((200, 600, 1000)):
        example = element(group, "g", id=f"rdm-example-{number + 1}")
        x, y, half = 60 + 99 * number, 211, 40
        side = half * sqrt(2)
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
            image(
                part,
                assets / f"rdm-{time}-{modality}.png",
                -k,
                -k,
                side,
                side,
                fit="none",
                clip_path=f"url(#triangle-{time})",
            )
        text(
            example,
            x,
            y + half + RSA["time_label_offset"],
            f"{time} ms",
            RSA["label_size"],
            anchor="middle",
            role="plot_label",
            id=f"rdm-time-label-{number + 1}",
        )
    text(group, 25, 189, "MEG", RSA["label_size"], anchor="middle", role="plot_label")
    text(group, 96, 189, "EEG", RSA["label_size"], anchor="middle", role="plot_label")


def load_curves(table):
    groups = defaultdict(list)
    with table.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["sensors"] == "all" and row["roi"] in {"EV", "LS"}:
                groups[row["modality"], row["roi"]].append(
                    tuple(float(row[key]) for key in ("ms", "rho", "lo", "hi"))
                )
    for key in (("meg", "EV"), ("meg", "LS"), ("eeg", "EV"), ("eeg", "LS")):
        group = sorted(groups[key])
        if len(group) != 421 or [row[0] for row in group] != list(range(-100, 2001, 5)):
            raise ValueError(f"Missing archived 200 Hz RSA values for {key}.")
        groups[key] = group
    return groups


def draw_curves(fig, table, style):
    curves = element(fig, "g", id="rsa")
    panel_letter(curves, 327, 20, "c")
    groups = load_curves(table)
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
    for modality, top, bottom in (("meg", 35, 118), ("eeg", 155, 238)):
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
        path(group, f"M{left},{top} V{bottom}", width=axis)
        for tick in (0, 0.06, 0.12):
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
    draw_rdm_examples(fig)
    draw_curves(fig, table, style)
    return fig
