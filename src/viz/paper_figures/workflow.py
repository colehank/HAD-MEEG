"""Figure 3 – the recording, denoising, and epoching workflow."""

from .svg import canvas, element, path, reserve_content_margin, stealth_arrow, text
from .typography import svg_points

PALETTE = {
    "process": "#f1f7fc",
    "process_border": "#c6dced",
    "process_ink": "#244e6b",
    "shared": "#e1efd7",
    "shared_border": "#a0ba87",
    "raw": "#e0e0e0",
    "raw_border": "#b2b2b2",
    "ink": "#181818",
    "source": "#686868",
}
WORKFLOW = {"line_width": 1.2, "note_size": 8.5, "line_spacing": 1.18}


def build_workflow(style):
    fig = canvas(600, 255, style["width_mm"], style["font"])
    reserve_content_margin(fig, style, 5, 595)
    p = PALETTE
    cfg = WORKFLOW
    rule = cfg["line_width"]
    points_per_unit = svg_points(fig, (), style["width_mm"])

    def box(parent, x, y, w, h, fill, stroke, *, radius=0, weight=1, **attrs):
        element(
            parent,
            "rect",
            x=x,
            y=y,
            width=w,
            height=h,
            rx=radius,
            fill=fill,
            stroke=stroke,
            stroke_width=weight,
            **attrs,
        )

    def slanted(parent, x, y, w, h, fill, stroke, *, slant=13, **attrs):
        path(
            parent,
            f"M{x + slant},{y} h{w - slant} l-{slant},{h} h-{w - slant} Z",
            fill=fill,
            stroke=stroke,
            width=1.2,
            **attrs,
        )

    def label(parent, x, y, line, second_line=None, *, role="body"):
        size = style["typography"][role] / points_per_unit
        lines = (line,) if second_line is None else (line, second_line)
        leading = size * style["text_scale"] * cfg["line_spacing"]
        for index, caption in enumerate(lines):
            baseline = y + (index - (len(lines) - 1) / 2) * leading
            text(parent, x, baseline, caption, size, anchor="middle", role=role)

    def step(parent, x, y, w, line, second_line=None):
        box(parent, x, y, w, 29, p["process"], p["process_ink"])
        label(parent, x + w / 2, y + 17.5, line, second_line)

    def region(name, x, y, w, h):
        group = element(fig, "g", id=name.lower())
        box(
            group,
            x,
            y,
            w,
            h,
            p["process"],
            p["process_border"],
            radius=12,
            weight=2,
            id=f"{name.lower()}-frame",
        )
        tag_width = 69
        box(
            group,
            x + 12,
            y - 9,
            tag_width,
            18,
            p["process"],
            p["process_border"],
            radius=4,
            weight=2,
        )
        label(group, x + 12 + tag_width / 2, y + 3.7, name, role="heading")
        return group

    element(
        fig,
        "rect",
        id="shared-data-frame",
        x=6,
        y=106,
        width=588,
        height=42,
        rx=7,
        fill="none",
        stroke="#c4c4c4",
        stroke_width=1.5,
        stroke_dasharray="6 5",
        aria_label="Shared data",
    )
    # Keep the routes above the dashed frame and behind the intermediate boxes.
    routes = element(fig, "g", id="vertical-routes")
    for key, x, start, end in (
        ("toward-denoising", 99, 35, 164),
        ("toward-epoching", 300, 165, 90.8),
        ("toward-epoched-data", 498, 90, 111),
    ):
        connector = element(routes, "g", id=key)
        stealth_arrow(connector, ((x, start), (x, end)), width=rule)

    slanted(fig, 21, 9, 156, 26, p["raw"], p["raw_border"])
    label(fig, 99, 26.5, "Raw recordings", role="heading")
    box(
        fig,
        21,
        54,
        156,
        36,
        p["process"],
        p["process_border"],
        radius=6,
        weight=2,
        id="bids-conversion-frame",
    )
    label(fig, 99, 75, "BIDS conversion", role="heading")

    shared = element(fig, "g", id="shared-data")
    for x, line, second_line in [
        (21, "BIDS-compliant raw data", None),
        (222, "Preprocessed data", "(per run)"),
        (420, "Epoched data", "(per participant)"),
    ]:
        slanted(shared, x, 112, 156, 29, p["shared"], p["shared_border"])
        label(shared, x + 78, 129, line, second_line, role="heading")

    clean = region("Denoising", 6, 165, 588, 63)
    step(clean, 18, 183, 113, "Bad channel fixing")
    step(clean, 147, 183, 114, "Line noise reduction")
    for y, line, second_line in (
        (168, "Third-order gradient", "compensation"),
        (198, "Re-reference", None),
    ):
        box(
            clean,
            309,
            y,
            106,
            27,
            p["process"],
            p["process_ink"],
            id="gradient-compensation-frame" if y == 168 else "rereference-frame",
        )
        label(clean, 362, y + 16.5, line, second_line)
    step(clean, 458, 183, 123, "ICA artifact reduction")
    stealth_arrow(clean, ((131, 197.5), (146, 197.5)), width=rule)
    # Each modality reaches ICA through its own connection.
    for y, mode, dy in ((181.5, "MEG", -5), (211.5, "EEG", 9)):
        stealth_arrow(clean, ((261, 197.5), (308, y)), width=rule)
        label(clean, 282, (197.5 + y) / 2 + dy, mode, role="annotation")
        stealth_arrow(clean, ((415, y), (457, 197.5)), width=rule)

    epo = region("Epoching", 214, 17, 380, 73)
    step(epo, 226, 46, 100, "Epoch each run", "(−0.1 s – 2 s)")
    step(epo, 351, 46, 100, "Align epochs’", "head position")
    step(epo, 472, 46, 110, "Concatenate", "epochs")
    stealth_arrow(epo, ((326, 60.5), (350, 60.5)), width=rule)
    stealth_arrow(epo, ((451, 60.5), (471, 60.5)), width=rule)
    stealth_arrow(epo, ((276, 46), (276, 34), (527, 34), (527, 45)), width=rule)
    for mode, line_y in (("EEG", 34), ("MEG", 60.5)):
        label(epo, 338.5, line_y - 4.5, mode, role="annotation")

    for key, credit in (
        ("bids-conversion", "MNE-BIDS"),
        ("denoising", "MNE, MNE-ICALabel, meegkit, PyPREP"),
        ("epoching", "MNE"),
    ):
        frame_id = f"{key}-frame"
        frame = fig.find(f".//*[@id='{frame_id}']")
        x, y, w, h = (float(frame.get(a)) for a in ("x", "y", "width", "height"))
        text(
            frame.getparent(),
            x + w - 12,
            y + h - 5,
            credit,
            cfg["note_size"],
            anchor="end",
            fill=p["source"],
            role="annotation",
            id=f"{key}-tool-note",
            data_inside_frame=frame_id,
        )

    legend = element(fig, "g", id="legend")
    icon_width, icon_height, legend_y = 26, 11, 239
    for key, x, caption in (
        ("raw", 290, "Input data"),
        ("process", 385, "Processing step"),
        ("shared", 516, "Shared data"),
    ):
        entry = element(legend, "g")
        icon = (entry, x, legend_y, icon_width, icon_height, p[key], p[f"{key}_border"])
        if key == "process":
            box(*icon, radius=2, weight=1.2, id=f"legend-{key}-icon")
        else:
            slanted(*icon, slant=5.5, id=f"legend-{key}-icon")
        text(
            entry,
            x + icon_width + 6,
            248,
            caption,
            9,
            role="legend",
            id=f"legend-{key}-label",
        )
    return fig
