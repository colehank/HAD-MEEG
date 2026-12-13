"""Drawing primitives and embedding for the standalone paper figures."""

import base64
import mimetypes
import re
import subprocess
from pathlib import Path

import pymupdf
from lxml import etree as ET

from . import FIGURE_RESOURCES

ASSETS = FIGURE_RESOURCES / "assets"
SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
FONT_SIZE = re.compile(r"(?P<value>\d+(?:\.\d+)?)(?P<unit>px|pt)?$")
CSS_FONT_SIZE = re.compile(
    r"(?P<prefix>\bfont(?:-size)?:\s*(?:(?:normal|italic|oblique|bold|bolder|lighter|[1-9]00)\s+)*)(?P<value>\d+(?:\.\d+)?)(?P<unit>px|pt)"
)


def element(parent, tag, **attrs):
    attrs = {key.replace("_", "-"): value for key, value in attrs.items()}
    return ET.SubElement(
        parent,
        f"{{{SVG}}}{tag}",
        {
            key: f"{value:.8g}" if isinstance(value, float) else str(value)
            for key, value in attrs.items()
        },
    )


def canvas(width, height, width_mm, font):
    return ET.Element(
        f"{{{SVG}}}svg",
        nsmap={None: SVG, "xlink": XLINK},
        attrib={
            "width": f"{width_mm}mm",
            "height": f"{width_mm * height / width:.8g}mm",
            "viewBox": f"0 0 {width} {height}",
            "font-family": font,
            "fill": "#161616",
        },
    )


def reserve_content_margin(root, style, left, right):
    """Inset a drawing uniformly; final typography is set in physical points."""
    edge = style["layout"]["content_edge_mm"]
    width_mm = style["width_mm"]
    if not 0 < 2 * edge < width_mm or right <= left:
        raise ValueError("Invalid figure content bounds or margins.")
    _, y, _, height = map(float, root.get("viewBox").split())
    width = (right - left) * width_mm / (width_mm - 2 * edge)
    x = (left + right - width) / 2
    root.set("viewBox", f"{x:.10g} {y:.10g} {width:.10g} {height:.10g}")
    root.set("height", f"{height * width_mm / width:.10g}mm")
    root.set("data-content-edge-mm", str(edge))


def text(
    parent, x, y, content, size, *, anchor="start", bold=False, role=None, **attrs
):
    node = element(
        parent,
        "text",
        x=x,
        y=y,
        font_size=size,
        font_weight="bold" if bold else "normal",
        text_anchor=anchor,
        **attrs,
    )
    if role:
        node.set("data-text-role", role)
    node.text = content
    return node


def path(
    parent, data, *, stroke="#161616", width=1, fill="none", linecap="round", **attrs
):
    return element(
        parent,
        "path",
        d=data,
        fill=fill,
        stroke=stroke,
        stroke_width=width,
        stroke_linecap=linecap,
        stroke_linejoin="round",
        **attrs,
    )


def arrow(parent, x1, y1, x2, y2, *, width=1.2, size=5, color="#161616"):
    dx, dy = x2 - x1, y2 - y1
    length = (dx**2 + dy**2) ** 0.5
    ux, uy = dx / length, dy / length
    bx, by = x2 - size * ux, y2 - size * uy
    z = size / 2.3
    path(parent, f"M{x1},{y1} L{bx},{by}", stroke=color, width=width)
    path(
        parent,
        f"M{x2},{y2} L{bx - z * uy},{by + z * ux} L{bx + z * uy},{by - z * ux} Z",
        stroke="none",
        fill=color,
    )


def stealth_arrow(parent, points, *, width=1.2, size=6.6):
    """Draw a routed connector with the notched arrowhead used in Figure 1."""
    (x1, y1), (x2, y2) = points[-2:]
    dx, dy = x2 - x1, y2 - y1
    length = (dx**2 + dy**2) ** 0.5
    ux, uy = dx / length, dy / length
    wing_x, wing_y = x2 - size * ux, y2 - size * uy
    notch_depth = size * 4 / 6.6
    notch = (x2 - notch_depth * ux, y2 - notch_depth * uy)
    half = size / 2
    left = (wing_x - half * uy, wing_y + half * ux)
    right = (wing_x + half * uy, wing_y - half * ux)
    shaft = " L".join(f"{x:.8g},{y:.8g}" for x, y in (*points[:-1], notch))
    head = " L".join(f"{x:.8g},{y:.8g}" for x, y in (points[-1], left, notch, right))
    path(parent, f"M{shaft}", width=width)
    path(parent, f"M{head} Z", stroke="none", fill="#161616")


def image(parent, source, x, y, width, height, *, fit="xMidYMid meet", **attrs):
    source = Path(source)
    mime, _ = mimetypes.guess_type(source.name)
    data = base64.b64encode(source.read_bytes()).decode("ascii")
    node = element(parent, "image", x=x, y=y, width=width, height=height, **attrs)
    node.set("preserveAspectRatio", fit)
    node.set(f"{{{XLINK}}}href", f"data:{mime};base64,{data}")
    return node


def panel(parent, source, key, box):
    """Place a vector panel and isolate all of its clip paths and references."""
    root = ET.parse(
        str(source), ET.XMLParser(resolve_entities=False, no_network=True)
    ).getroot()
    ids = {
        node.get("id"): f"{key}-{node.get('id')}"
        for node in root.iter()
        if node.get("id")
    }
    for node in root.iter():
        if node.get("id"):
            node.set("id", ids[node.get("id")])
        if node.tag == f"{{{SVG}}}style" and (node.text or "").strip().startswith("*{"):
            node.text = f"#{key} {node.text.strip()}"
        for attr, value in list(node.attrib.items()):
            if attr.rsplit("}", 1)[-1] == "href" and value.startswith("#"):
                node.set(attr, "#" + ids.get(value[1:], value[1:]))
            elif "url(#" in value:
                node.set(
                    attr,
                    re.sub(
                        r"url\(#([^)]*)\)",
                        lambda m: f"url(#{ids.get(m[1], m[1])})",
                        value,
                    ),
                )
    for metadata in root.findall(f"{{{SVG}}}metadata"):
        root.remove(metadata)
    for attr, value in zip(("x", "y", "width", "height"), box, strict=True):
        root.set(attr, f"{value:.8g}")
    root.set("id", key)
    parent.append(root)
    return root


def panel_letter(parent, x, y, letter):
    text(parent, x, y, letter, 16, bold=True, role="panel")


def svg_pdf(root):
    result = subprocess.run(
        ["rsvg-convert", "--format=pdf"],
        input=ET.tostring(root),
        stdout=subprocess.PIPE,
        check=True,
    )
    return pymupdf.open(stream=result.stdout, filetype="pdf")


def scale_text(root, scale):
    if scale == 1:
        return

    def size(match):
        return f"{float(match['value']) * scale:.8g}{match['unit'] or ''}"

    for node in root.iter(f"{{{SVG}}}text", f"{{{SVG}}}tspan"):
        if value := node.get("font-size"):
            node.set("font-size", FONT_SIZE.sub(size, value))
        if value := node.get("style"):
            node.set(
                "style",
                CSS_FONT_SIZE.sub(lambda match: match["prefix"] + size(match), value),
            )
