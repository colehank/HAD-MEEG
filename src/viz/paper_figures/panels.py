"""Place statistical SVGs in the named rectangles of the paper layout templates."""

from lxml import etree as ET

from . import FIGURE_RESOURCES, QUALITY_FIGURES
from .layout import PANEL_COLUMNS, select_svg_elements
from .svg import panel

QUALITY_SOURCE = "participant-quality.svg"
PANEL_FILES = {
    "fig4": {"psd": "prepshow-fline/fline.svg", "ica": "prepshow-ica/ica.svg"},
    **{name: {"quality": QUALITY_SOURCE} for name in QUALITY_FIGURES},
}
FIGUREFIRST = "http://flyranch.github.io/figurefirst/"


def compose(style, name, generated):
    layout = "fig6" if name in QUALITY_FIGURES else name
    template = FIGURE_RESOURCES / "figure_layouts" / f"{layout}.svg"
    root = ET.parse(template, ET.XMLParser(resolve_entities=False, no_network=True))
    fig = root.getroot()
    guides = fig.find('.//*[@id="panel-guides"]')
    boxes = {
        axis.get(f"{{{FIGUREFIRST}}}name"): tuple(
            float(axis.getparent().get(coordinate))
            for coordinate in ("x", "y", "width", "height")
        )
        for axis in guides.iter(f"{{{FIGUREFIRST}}}axis")
    }
    fig.remove(guides)
    _, _, drawing_w, drawing_h = map(float, fig.get("viewBox").split())
    width = style["width_mm"]
    if name in QUALITY_FIGURES:
        source_height = (
            3 * style["row_height_mm"] + style.get("inset_extra_height_mm", 28)
            if style.get("snr_layout") in {"overall-inset", "overall-right"}
            else 4 * style["row_height_mm"] + style["layout"]["panel_gap_mm"]
        )
        boxes["quality"] = (0, 0, drawing_w, source_height * drawing_w / width)
        drawing_h = (source_height + 2 * style["layout"]["edge_mm"]) * drawing_w / width
        fig.set("viewBox", f"0 0 {drawing_w:.8g} {drawing_h:.8g}")
    fig.set("width", f"{width}mm")
    fig.set("height", f"{width * drawing_h / drawing_w:.8g}mm")
    fig.set("font-family", style["font"])
    for key, filename in PANEL_FILES[name].items():
        panel(fig, generated / filename, key, boxes[key])
    if name in QUALITY_FIGURES:
        # Render all rows on a common participant grid, then lay out each pair.
        fig = select_svg_elements(fig, (*PANEL_COLUMNS[name][0], "panel-letters"))
    return fig
