"""Place statistical SVGs in the named rectangles of the paper layout templates."""

from lxml import etree as ET

from . import FIGURE_RESOURCES
from .svg import panel

FIGURE6_SOURCE = "figure-6-sensor-minimum.svg"
FIGURE6_LABELED_SOURCE = "figure-6-participant-axes.svg"
PANEL_FILES = {
    "fig4": {"psd": "prepshow-fline/fline.svg", "ica": "prepshow-ica/ica.svg"},
    "fig6": {"quality": FIGURE6_SOURCE},
}
FIGUREFIRST = "http://flyranch.github.io/figurefirst/"


def compose(style, name, generated, *, standalone_panels=False):
    template = FIGURE_RESOURCES / "figure_layouts" / f"{name}.svg"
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
    fig.set("width", f"{width}mm")
    fig.set("height", f"{width * drawing_h / drawing_w:.8g}mm")
    fig.set("font-family", style["font"])
    files = (
        {"quality": FIGURE6_LABELED_SOURCE}
        if name == "fig6" and standalone_panels
        else PANEL_FILES[name]
    )
    for key, filename in files.items():
        panel(fig, generated / filename, key, boxes[key])
    return fig
