"""Apply physical font sizes after all SVG panels have been placed."""

import re

from . import QUALITY_FIGURES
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
    if figure in QUALITY_FIGURES and content in {"M", "E"}:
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
        add_channel_label_halos(root, style)
    if figure in QUALITY_FIGURES:
        quality = root.find(f"{VIEWPORT}[@id='quality']")
        if quality is not None:
            scale = svg_points(root, (quality,), style["width_mm"])
            position_modality_letters(root, sizes["tick"] * style["text_scale"], scale)


def add_channel_label_halos(root, style):
    """Add a translucent white stroke around glyphs, beneath their black fill."""
    for node in root.iter(TEXT):
        content = "".join(node.itertext())
        if not CHANNEL_NAME.fullmatch(content) or content.endswith(
            ("-raw", "-cleaned")
        ):
            continue
        points = svg_points(root, tuple(node.iterancestors()), style["width_mm"])
        node.set("stroke", "white")
        node.set("stroke-opacity", str(style["channel_label_halo_alpha"]))
        node.set("stroke-width", f"{style['channel_label_halo_width_pt'] / points:.8g}")
        node.set("stroke-linejoin", "round")
        node.set("paint-order", "stroke fill")
        node.set("data-channel-label-halo", content)
