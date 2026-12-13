"""Apply physical font sizes after all SVG panels have been placed."""

import re

from pymupdf import Font

from .svg import SVG, element

TEXT = f"{{{SVG}}}text"
TSPAN = f"{{{SVG}}}tspan"
VIEWPORT = f"{{{SVG}}}svg"
ICA_ROW_LABELS = {"cardio", "saccade", "blink"}
CHANNEL_NAME = re.compile(r"^(?:MEG|EEG)-[A-Za-z0-9]+$")


def inline_style(node):
    return dict(
        (key.strip(), value.strip())
        for key, value in (
            rule.split(":", 1)
            for rule in node.get("style", "").split(";")
            if ":" in rule
        )
    )


def set_style(node, properties):
    if properties:
        node.set(
            "style", ";".join(f"{key}:{value}" for key, value in properties.items())
        )
    else:
        node.attrib.pop("style", None)


def paint_property(node, key, default):
    """Resolve the inline presentation attributes used by the source figures."""
    for ancestor in (node, *node.iterancestors()):
        value = inline_style(ancestor).get(key, ancestor.get(key))
        if value is not None:
            return value
    return default


def svg_points(root, ancestors, width_mm):
    scale = width_mm * 72 / 25.4 / float(root.get("viewBox").split()[2])
    for node in ancestors:
        if node is not root and node.tag == VIEWPORT:
            _, _, width, height = map(float, node.get("viewBox").split())
            scale *= min(
                float(node.get("width")) / width, float(node.get("height")) / height
            )
    return scale


def text_role(node, ancestor_ids, figure):
    role = node.get("data-text-role")
    if role:
        return role
    if "panel-letters" in ancestor_ids:
        return "panel"
    if figure == "fig5":
        return "tree"
    if any("-xtick_" in key or "-ytick_" in key for key in ancestor_ids):
        return "tick"
    if any("-matplotlib.axis_" in key for key in ancestor_ids):
        return "axis"
    if any("-legend_" in key for key in ancestor_ids):
        return "legend"
    content = "".join(node.itertext()).strip()
    if figure == "fig6" and content in {"M", "E"}:
        return "superscript"
    if figure == "fig4" and content in ICA_ROW_LABELS:
        return "axis"
    if figure == "fig4":
        return "plot_label"
    if paint_property(node, "font-weight", "") == "bold":
        return "heading"
    return "body"


def normalize_math_label(node):
    """Turn the plotted unit/exponent and Pearson r labels into editable text."""
    spans = node.findall(TSPAN)
    if not spans or any(
        part.get("x") is None or part.get("y") is None for part in spans
    ):
        return
    spans.sort(key=lambda part: float(part.get("x")))
    baseline = float(spans[0].get("y"))
    size = float(inline_style(spans[0])["font-size"].removesuffix("px"))
    left, right = (float(part.get("x")) for part in (spans[0], spans[-1]))
    node.set("x", f"{(left + right + size / 3) / 2:.8g}")
    node.set("y", str(baseline))
    node.set("text-anchor", "middle")
    content = [
        "²" if part.text == "2" and float(part.get("y")) < baseline else part.text
        for part in spans
    ]
    content = "".join(content).replace("\N{NO-BREAK SPACE}", " ")
    for part in spans:
        node.remove(part)
    if content.endswith("Pearson r)"):
        node.text = content[:-2]
        r = element(node, "tspan", font_style="italic")
        r.text, r.tail = "r", ")"
    else:
        node.text = content


def position_modality_letters(root, tick_pt, scale):
    labels = list(root.iter(TEXT))
    for mark in (
        node for node in labels if node.get("data-text-role") == "superscript"
    ):
        x, y = float(mark.get("x")), float(mark.get("y"))
        tick = min(
            (
                node
                for node in labels
                if node.get("data-text-role") == "tick"
                and node.text.isdigit()
                and node.get("x")
                and node.get("y")
            ),
            key=lambda node: (
                abs(float(node.get("x")) - x) + abs(float(node.get("y")) - y)
            ),
        )
        # Helvetica and Arial both use a 0.556 em advance for lining digits.
        tick_width = 0.556 * tick_pt * len(tick.text)
        gap = 0.09 * tick_pt
        rise = 0.45 * tick_pt
        mark.set("x", f"{float(tick.get('x')) + (tick_width / 2 + gap) / scale:.8g}")
        mark.set("y", f"{float(tick.get('y')) - rise / scale:.8g}")


def normalize_typography(root, figure, style, sizes):
    for node in root.iter(TEXT):
        normalize_math_label(node)
        ancestors = tuple(node.iterancestors())
        ancestor_ids = {parent.get("id", "") for parent in ancestors}
        role = text_role(node, ancestor_ids, figure)
        if "taxonomy-inset" in ancestor_ids:
            role = "taxonomy_inset"
        node.set("data-text-role", role)
        properties = inline_style(node)
        properties.pop("font-family", None)
        if role in sizes:
            points = svg_points(root, ancestors, style["width_mm"])
            properties.pop("font-size", None)
            node.set("font-size", f"{sizes[role] / points:.8g}")
            node.set("data-font-size-pt", f"{sizes[role] * style['text_scale']:.8g}")
        node.set("font-family", style["font"])
        set_style(node, properties)
    if figure == "fig4":
        add_channel_label_backgrounds(root, style)
    if figure == "fig6":
        quality = root.find(f"{VIEWPORT}[@id='quality']")
        if quality is not None:
            scale = svg_points(root, (quality,), style["width_mm"])
            position_modality_letters(root, sizes["tick"] * style["text_scale"], scale)


def add_channel_label_backgrounds(root, style):
    """Protect channel names from overplotted traces with a translucent white box."""
    font = Font(style["font"])
    for node in list(root.iter(TEXT)):
        content = "".join(node.itertext())
        if not CHANNEL_NAME.fullmatch(content) or content.endswith(
            ("-raw", "-cleaned")
        ):
            continue
        size = float(node.get("font-size"))
        mm = (
            svg_points(root, tuple(node.iterancestors()), style["width_mm"]) * 25.4 / 72
        )
        pad = style["channel_label_padding_mm"] / mm
        cursor, bounds = 0, []
        for char in content:
            box = font.glyph_bbox(ord(char))
            bounds.append((cursor + box.x0, box.y0, cursor + box.x1, box.y1))
            cursor += font.glyph_advance(ord(char))
        x, y = float(node.get("x")), float(node.get("y"))
        anchor = paint_property(node, "text-anchor", "start")
        start = x - size * cursor * {"start": 0, "middle": 0.5, "end": 1}[anchor]
        left = start + size * min(box[0] for box in bounds) - pad
        right = start + size * max(box[2] for box in bounds) + pad
        # Right-aligned labels end at the trace boundary; keep their background
        # inside that same boundary so the original panel margins are retained.
        if anchor == "end":
            right = min(right, x)
        top = y - size * max(box[3] for box in bounds) - pad
        bottom = y - size * min(box[1] for box in bounds) + pad
        parent = node.getparent()
        box = element(
            parent,
            "rect",
            x=left,
            y=top,
            width=right - left,
            height=bottom - top,
            rx=pad / 2,
            fill="white",
            fill_opacity=style["channel_label_background_alpha"],
            stroke="none",
            data_channel_label=content,
            transform=node.get("transform", ""),
        )
        parent.insert(parent.index(node), box)
