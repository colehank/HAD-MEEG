"""Use common printed gutters and y-axis offsets in the assembled figures."""

import re
from copy import deepcopy
from math import ceil, floor

from PIL import Image

from .ellipsis import position_ellipsis
from .rsa import RDM_TIMES_MS, rdm_axis_path
from .svg import SVG, element, svg_pdf
from .typography import (
    ICA_ROW_LABELS,
    TEXT,
    inline_style,
    paint_property,
    set_style,
    svg_points,
)

GROUP = f"{{{SVG}}}g"
PATH = f"{{{SVG}}}path"
USE = f"{{{SVG}}}use"
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
PANEL_COLUMNS = {
    "fig4": (("psd", "ica"),),
    "fig5": (("dataset-root", "derivatives-and-stimuli"), ("raw-recordings",)),
    "fig6": (("quality-subfigure_1", "quality-subfigure_2"),),
    "fig7": (("quality-snr-distributions", "quality-snr-topomaps"),),
    "fig8": (("roi-reference", "example-rdms"), ("rsa",)),
}
BOUNDS_DPI = 254  # Measure at 0.1 mm per pixel.
MM_PER_PIXEL = 25.4 / BOUNDS_DPI


def millimetres_per_unit(root, node, width_mm):
    return svg_points(root, tuple(node.iterancestors()), width_mm) * 25.4 / 72


def y_spine(axes, axis_x):
    for patch in axes.findall(GROUP):
        if "-patch_" not in patch.get("id", ""):
            continue
        for path in patch.findall(PATH):
            d = path.get("d", "")
            coords = list(map(float, NUMBER.findall(d)))
            if len(coords) != 4 or not d.lstrip().startswith("M"):
                continue
            x1, y1, x2, y2 = coords
            if abs(x1 - axis_x) < 0.001 and abs(x2 - axis_x) < 0.001 and y1 != y2:
                return min(y1, y2), max(y1, y2)
    return None


def y_axis_groups(root):
    for axis in root.iter(GROUP):
        if "-matplotlib.axis_" not in axis.get("id", ""):
            continue
        ticks = []
        for group in axis.findall(GROUP):
            if "-ytick_" not in group.get("id", ""):
                continue
            label = group.find(f".//{TEXT}")
            mark = group.find(f".//{USE}")
            if label is not None and mark is not None:
                if paint_property(label, "text-anchor", "start") == "end":
                    ticks.append((label, mark))
        if not ticks:
            continue
        axis_x = float(ticks[0][1].get("x"))
        bounds = y_spine(axis.getparent(), axis_x)
        if bounds is not None:
            yield axis, ticks, axis_x, bounds


def locate_y_title(group, x, y, line_gap):
    lines = list(group.iter(TEXT))
    for child in list(group):
        group.remove(child)
    for i, label in enumerate(lines):
        left = x - (len(lines) - 1 - i) * line_gap
        label.set("x", f"{left:.8g}")
        label.set("y", f"{y:.8g}")
        label.set("transform", f"rotate(-90 {left:.8g} {y:.8g})")
        properties = inline_style(label)
        properties["text-anchor"] = "middle"
        set_style(label, properties)
        group.append(label)


def align_svg_y_axes(root, style):
    gaps = style["layout"]
    axes = list(y_axis_groups(root))
    reliability_spines = [
        bounds
        for axis, _, _, bounds in axes
        if axis.get("id").startswith("reliability-")
    ]
    for axis, ticks, axis_x, bounds in axes:
        mm = millimetres_per_unit(root, axis, style["width_mm"])
        for label, mark in ticks:
            tick_y = float(mark.get("y"))
            size = float(label.get("font-size"))
            label.set("x", f"{axis_x - gaps['y_tick_gap_mm'] / mm:.8g}")
            label.set("y", f"{tick_y + 0.36 * size:.8g}")
            label.attrib.pop("transform", None)
        if axis.get("id").startswith("reliability-"):
            bounds = (
                min(b[0] for b in reliability_spines),
                max(b[1] for b in reliability_spines),
            )
        midpoint = sum(bounds) / 2
        for group in axis.findall(GROUP):
            if "-text_" in group.get("id", ""):
                if len(list(group.iter(TEXT))) > 1:
                    viewport = next(
                        node
                        for node in axis.iterancestors()
                        if node.tag == f"{{{SVG}}}svg"
                    )
                    viewport.set("overflow", "visible")
                locate_y_title(
                    group,
                    axis_x - gaps["y_label_gap_mm"] / mm,
                    midpoint,
                    gaps["y_label_line_mm"] / mm,
                )


def select_svg_elements(root, identifiers):
    clone = deepcopy(root)
    keep = {clone.find(f".//*[@id='{key}']") for key in identifiers}
    if None in keep:
        raise ValueError(f"Missing layout panel: {identifiers}")
    branches = {ancestor for node in keep for ancestor in node.iterancestors()}
    for ancestor in branches:
        if ancestor in keep:
            continue
        for child in list(ancestor):
            if (
                child not in branches
                and child not in keep
                and child.tag not in {f"{{{SVG}}}defs", f"{{{SVG}}}style"}
            ):
                ancestor.remove(child)
    return clone


def ink_mask(root, identifiers=None, *, dpi=BOUNDS_DPI):
    if identifiers is not None:
        root = select_svg_elements(root, identifiers)
    with svg_pdf(root) as pdf:
        pixels = pdf[0].get_pixmap(dpi=dpi, alpha=True)
        image = Image.frombytes("RGBA", (pixels.width, pixels.height), pixels.samples)
    return image.getchannel("A")


def mask_bounds(mask, *, dpi=BOUNDS_DPI):
    bounds = mask.getbbox()
    if bounds is None:
        raise ValueError("Cannot measure an empty drawing.")
    return tuple(coordinate * (25.4 / dpi) for coordinate in bounds)


def ink_bounds(root, identifiers=None, *, dpi=BOUNDS_DPI):
    return mask_bounds(ink_mask(root, identifiers, dpi=dpi), dpi=dpi)


def translate_panel(root, identifiers, dx, dy, width):
    for key in identifiers:
        node = root.find(f".//*[@id='{key}']")
        mm = millimetres_per_unit(root, node, width)
        parent = node.getparent()
        group = element(
            parent, "g", transform=f"translate({dx / mm:.8g} {dy / mm:.8g})"
        )
        parent.insert(parent.index(node), group)
        group.append(node)


def vertical_label_baseline(root, key):
    with svg_pdf(select_svg_elements(root, (key,))) as pdf:
        span = pdf[0].get_texttrace()[0]
    return span["chars"][0][2][0] * 25.4 / 72


def align_ica_y_titles(root, width):
    psd = root.find(".//*[@id='psd']")
    ica = root.find(".//*[@id='ica']")
    reference = next(
        label.getparent().get("id")
        for label in psd.iter(TEXT)
        if label.get("data-text-role") == "axis"
        and label.get("transform", "").startswith("rotate(-90 ")
    )
    baseline = vertical_label_baseline(root, reference)
    for label in list(ica.iter(TEXT)):
        if label.text not in ICA_ROW_LABELS:
            continue
        group = label.getparent()
        key = group.get("id")
        topomap = group.getparent().find(f".//{{{SVG}}}image").get("id")
        _, image_top, _, image_bottom = ink_bounds(root, (topomap,))
        _, label_top, _, label_bottom = ink_bounds(root, (key,))
        translate_panel(
            root,
            (key,),
            baseline - vertical_label_baseline(root, key),
            (image_top + image_bottom - label_top - label_bottom) / 2,
            width,
        )


def align_quality_y_titles(root, width):
    """Keep the map-row title on the same vertical baseline as all quality axes."""
    reference = root.find(".//*[@id='quality-snr-distributions']")
    titles = root.xpath(
        ".//*[@id='quality-snr-map-y-title' or starts-with(@id, 'quality-snr-map-y-title-')]"
    )
    if reference is None or not titles:
        return
    label = next(
        node
        for node in reference.iter(TEXT)
        if node.get("data-text-role") == "axis"
        and node.get("transform", "").startswith("rotate(-90 ")
    )
    source_key = label.getparent().get("id")
    baseline = vertical_label_baseline(root, source_key)
    for title in titles:
        title_key = title.get("id")
        if len(list(title.iter(TEXT))) > 1:
            with svg_pdf(select_svg_elements(root, (title_key,))) as pdf:
                target_baseline = (
                    max(
                        char[2][0]
                        for span in pdf[0].get_texttrace()
                        for char in span["chars"]
                    )
                    * 25.4
                    / 72
                )
        else:
            target_baseline = vertical_label_baseline(root, title_key)
        dx = baseline - target_baseline
        translate_panel(root, (title_key,), dx, 0, width)


def separate_panel_letters(root, keys, width):
    container = root.find(".//*[@id='panel-letters']")
    if container is None:
        container = element(root, "g", id="panel-letters")
        labels = [
            root.find(f".//*[@id='{key}']//{TEXT}[@data-text-role='panel']")
            for key in keys
        ]
    else:
        labels = list(container)

    letter_metrics = {}
    for key, label in zip(keys, labels, strict=True):
        identifier = f"letter-{key}"
        label.set("id", identifier)
        left, top, right, bottom = ink_bounds(root, (identifier,))
        mm = millimetres_per_unit(root, label, width)
        x, y = (float(label.get(coord)) * mm for coord in ("x", "y"))
        letter_metrics[key] = (label, left - x, y - top, right - left, bottom - y)
        label.set("font-weight", "bold")
        container.append(label)
    return letter_metrics


def label_row(keys, masks, bounds, letters, gap):
    ascent = max(letters[key][2] for key in keys)
    descent = max(letters[key][4] for key in keys)
    for key in keys:
        left, top, _, _ = bounds[key]
        _, _, letter_ascent, width, letter_descent = letters[key]
        baseline = top + ascent
        nearby_content = masks[key].crop(
            (
                floor((left - gap) / MM_PER_PIXEL),
                floor((baseline - letter_ascent - gap) / MM_PER_PIXEL),
                ceil((left + width + gap) / MM_PER_PIXEL),
                ceil((baseline + letter_descent + gap) / MM_PER_PIXEL),
            )
        )
        if nearby_content.getbbox():
            return ascent, ascent + descent + gap
    return ascent, 0


def match_rdm_width(root, masks, bounds, width):
    first = bounds["roi-reference"]
    second = bounds["example-rdms"]
    difference = (first[2] - first[0]) - (second[2] - second[0])
    # Keep all diamonds the same size while spacing their centres evenly.
    for key, offset in (
        ("rdm-example-2", difference / 2),
        ("rdm-example-3", difference),
    ):
        translate_panel(root, (key,), offset, 0, width)
    axis = root.find(".//*[@id='rdm-example-x-axis']")
    if axis is not None:
        left, right = [root.find(f".//*[@id='rdm-ellipsis-{i}']") for i in range(2)]
        axis_y = float(axis.get("data-axis-y"))
        dx = difference / millimetres_per_unit(root, right, width)
        position_ellipsis(right, float(right.get("data-center-x")) + dx, axis_y)
        axis.set("d", rdm_axis_path(left, right, axis_y))
        label = root.find(".//*[@id='rdm-time-axis-label']")
        label.set("x", f"{float(label.get('x')) + dx / 2:.8g}")
    masks["example-rdms"] = ink_mask(root, ("example-rdms",))
    bounds["example-rdms"] = mask_bounds(masks["example-rdms"])


def align_rdm_legend(root, width):
    """Align the bottom of the colour key to the medial-view silhouettes."""
    bottom = ink_bounds(root, ("medial-left", "medial-right"), dpi=508)[3]
    end = ink_bounds(root, ("rdm-legend",), dpi=508)[3]
    translate_panel(root, ("rdm-legend",), 0, bottom - end, width)


def align_workflow_notes(root, style):
    gaps = style["layout"]
    for note in list(root.iter(TEXT)):
        frame = note.get("data-inside-frame")
        if frame is None:
            continue
        key = note.get("id")
        _, _, frame_right, frame_bottom = ink_bounds(root, (frame,))
        _, _, note_right, note_bottom = ink_bounds(root, (key,))
        translate_panel(
            root,
            (key,),
            frame_right - note_right - gaps["workflow_tool_right_mm"],
            frame_bottom - note_bottom - gaps["workflow_tool_bottom_mm"],
            style["width_mm"],
        )


def space_workflow_legend(root, style):
    width = style["width_mm"]
    gaps = style["layout"]
    legend = root.find(".//*[@id='legend']")
    # Set visible gaps from the right edge back toward the start of the row.
    right = ink_bounds(root, ("denoising-frame",))[2]
    for entry in reversed(list(legend)):
        icon, label = (node.get("id") for node in entry)
        icon_left, _, icon_right, _ = ink_bounds(root, (icon,))
        label_left, _, label_right, _ = ink_bounds(root, (label,))
        label_shift = right - label_right
        icon_shift = (
            label_left + label_shift - gaps["workflow_legend_label_mm"] - icon_right
        )
        translate_panel(root, (label,), label_shift, 0, width)
        translate_panel(root, (icon,), icon_shift, 0, width)
        right = icon_left + icon_shift - gaps["workflow_legend_gap_mm"]


def trim_vertical_margins(root, style):
    """Set the native diagrams' outer top/bottom margins without scaling text."""
    _, top, _, bottom = ink_bounds(root)
    x, y, width, _ = map(float, root.get("viewBox").split())
    edge = style["layout"]["edge_mm"]
    units_per_mm = width / style["width_mm"]
    height_mm = bottom - top + 2 * edge
    root.set(
        "viewBox",
        f"{x:.10g} {y + (top - edge) * units_per_mm:.10g} {width:.10g} {height_mm * units_per_mm:.10g}",
    )
    root.set("height", f"{height_mm:.10g}mm")


def pack_panels(root, figure, style):
    if figure == "fig1":
        trim_vertical_margins(root, style)
        return
    if figure == "fig3":
        align_workflow_notes(root, style)
        space_workflow_legend(root, style)
        trim_vertical_margins(root, style)
        return
    if figure == "fig2":
        width = style["width_mm"]
        height = float(root.get("height").removesuffix("mm"))
        left, top, right, bottom = ink_bounds(root, ("taxonomy",))
        translate_panel(
            root,
            ("taxonomy",),
            (width - left - right) / 2,
            (height - top - bottom) / 2,
            width,
        )
        return
    if figure not in PANEL_COLUMNS:
        return
    columns = PANEL_COLUMNS[figure]
    gap = style["layout"]["panel_gap_mm"]
    edge = style["layout"]["edge_mm"]
    label_gap = style["layout"]["label_gap_mm"]
    width = style["width_mm"]
    if figure == "fig7":
        align_quality_y_titles(root, width)
    keys = [key for column in columns for key in column]
    letters = separate_panel_letters(root, keys, width)
    if figure == "fig4":
        align_ica_y_titles(root, width)
    masks = {key: ink_mask(root, (key,)) for key in keys}
    bounds = {key: mask_bounds(mask) for key, mask in masks.items()}
    if figure == "fig8":
        match_rdm_width(root, masks, bounds, width)
    top_row = tuple(column[0] for column in columns)
    first_row = label_row(top_row, masks, bounds, letters, label_gap)
    rows = dict.fromkeys(top_row, first_row)
    for key in keys:
        if key not in rows:
            rows[key] = label_row((key,), masks, bounds, letters, label_gap)
    if figure == "fig8":
        first, second, curves = [bounds[key] for key in keys]
        # The highest tick label overhangs the MEG plot. Start the ROI row
        # at the plot itself so both columns have matching upper edges.
        spine = root.find(".//*[@id='rsa-meg-y-axis']")
        top = ink_bounds(root, ("rsa-meg-y-axis",))[1]
        cap = (
            float(spine.get("stroke-width"))
            * millimetres_per_unit(root, spine, width)
            / 2
        )
        tick_overhang = round((top + cap - curves[1]) / MM_PER_PIXEL) * MM_PER_PIXEL
        ascent, header = rows["roi-reference"]
        rows["roi-reference"] = ascent, header + tick_overhang
        rdm_axis = root.find(".//*[@id='rdm-example-x-axis']")
        rdm_baseline = (
            ("rdm-example-x-axis",)
            if rdm_axis is not None
            else tuple(f"rdm-{time}ms" for time in RDM_TIMES_MS)
        )
        rdm_bottom = ink_bounds(root, rdm_baseline)[3]
        spine_bottom = ink_bounds(root, ("rsa-eeg-x-axis",))[3]
        lower_row = tick_overhang + first[3] - first[1] + gap + rows["example-rdms"][1]
        translate_panel(
            root,
            ("rsa-eeg",),
            0,
            curves[1] + lower_row + rdm_bottom - second[1] - spine_bottom,
            width,
        )
        bounds["rsa"] = ink_bounds(root, ("rsa",))
        # Match the two time-axis spines and their axis labels.
        left_bottom = lower_row + second[3] - second[1]
        right_bottom = bounds["rsa"][3] - curves[1]
        translate_panel(
            root,
            ("rdm-time-axis-label",)
            if rdm_axis is not None
            else tuple(f"rdm-time-label-{i}" for i in range(1, 4)),
            0,
            right_bottom - left_bottom,
            width,
        )
        bounds["example-rdms"] = ink_bounds(root, ("example-rdms",))

    column_heights = [
        sum(rows[key][1] + bounds[key][3] - bounds[key][1] for key in column)
        + gap * (len(column) - 1)
        for column in columns
    ]
    column_edges = [
        (min(bounds[key][0] for key in column), max(bounds[key][2] for key in column))
        for column in columns
    ]
    if figure == "fig8":
        # Place a and b against the same left and right edges after width matching.
        column_edges[0] = (
            0,
            max(bounds[key][2] - bounds[key][0] for key in columns[0]),
        )
    column_gap = gap
    if figure == "fig5":
        column_gap = max(
            gap,
            width
            - 2 * style["layout"]["content_edge_mm"]
            - sum(right - left for left, right in column_edges),
        )
    grid_width = sum(right - left for left, right in column_edges) + column_gap * (
        len(columns) - 1
    )
    if grid_width > width - 2:
        raise ValueError(
            f"{figure} needs {grid_width + 2:.1f} mm for its panel gutters"
        )
    next_column = (width - grid_width) / 2
    ink_bottom = 0
    mm = width / float(root.get("viewBox").split()[2])
    for column, (left, right), column_height in zip(
        columns, column_edges, column_heights, strict=True
    ):
        y = edge
        for key in column:
            body_left, top, _, bottom = bounds[key]
            reference_x = body_left if figure == "fig8" else left
            ascent, header = rows[key]
            label, bearing, *_ = letters[key]
            label.set("x", f"{(next_column - bearing) / mm:.8g}")
            bottom_offset = (
                max(column_heights) - column_height
                if figure == "fig5" and key == column[-1]
                else 0
            )
            # A panel spanning both rows keeps its letter on the top row.
            letter_offset = bottom_offset if len(column) > 1 else 0
            label.set("y", f"{(y + ascent + letter_offset) / mm:.8g}")
            translate_panel(
                root,
                (key,),
                next_column - reference_x,
                y + header + bottom_offset - top,
                width,
            )
            y += header + bottom - top + gap + bottom_offset
        ink_bottom = max(ink_bottom, y - gap)
        next_column += right - left + column_gap
    height_mm = ink_bottom + edge
    view_width = float(root.get("viewBox").split()[2])
    root.set("viewBox", f"0 0 {view_width:g} {height_mm * view_width / width:.8g}")
    root.set("height", f"{height_mm:.8g}mm")
    if figure == "fig8":
        # Align within panel a without shifting either of the two time axes.
        align_rdm_legend(root, width)
