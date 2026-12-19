"""Three short, equally spaced continuation dashes on the connected baseline."""

from .svg import element


def ellipsis_dimensions(style, mm_per_unit):
    """Convert shared physical dash length and clear gap to drawing units."""
    layout = style["layout"]
    return layout["ellipsis_dash_mm"] / mm_per_unit, layout[
        "ellipsis_gap_mm"
    ] / mm_per_unit


def ellipsis_geometry(center, length, gap):
    """Return the adjacent line ends and three segments with four equal clear gaps."""
    if length <= 0 or gap <= 0:
        raise ValueError("Continuation length and gap must be positive.")
    starts = (center + i * (length + gap) - length / 2 for i in (-1, 0, 1))
    segments = tuple((start, start + length) for start in starts)
    return segments[0][0] - gap, segments[-1][1] + gap, segments


def position_ellipsis(group, center, y):
    """Reposition the three dashes together after panel packing."""
    length = float(group.get("data-dash-length"))
    gap = float(group.get("data-dash-gap"))
    left, right, segments = ellipsis_geometry(center, length, gap)
    for name, value in (
        ("center-x", center),
        ("left", left),
        ("right", right),
        ("y", y),
    ):
        group.set(f"data-{name}", f"{value:.10g}")
    for node, (start, end) in zip(group, segments, strict=True):
        node.set("x1", f"{start:.10g}")
        node.set("x2", f"{end:.10g}")
        node.set("y1", f"{y:.10g}")
        node.set("y2", f"{y:.10g}")


def draw_ellipsis(parent, center, y, length, gap, *, width, key, color="#161616"):
    group = element(parent, "g", id=key, data_dash_length=length, data_dash_gap=gap)
    for _ in range(3):
        element(group, "line", stroke=color, stroke_width=width, stroke_linecap="butt")
    position_ellipsis(group, center, y)
    return group
