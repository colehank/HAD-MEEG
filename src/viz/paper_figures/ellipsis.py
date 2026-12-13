"""Three-dot continuations with equal visible clearances and a shared centerline."""

from math import isclose

from .svg import element


def ellipsis_dimensions(style, mm_per_unit):
    """Convert the common physical diameter and clear gap to drawing units."""
    layout = style["layout"]
    return (
        layout["ellipsis_dot_diameter_mm"] / mm_per_unit,
        layout["ellipsis_gap_mm"] / mm_per_unit,
    )


def ellipsis_geometry(center, diameter, gap):
    """Return line ends and dot centers; all four ink-to-ink gaps equal gap."""
    if diameter <= 0 or gap <= 0:
        raise ValueError("Ellipsis diameter and gap must be positive.")
    radius = diameter / 2
    half_width = (3 * diameter + 4 * gap) / 2
    left, right = center - half_width, center + half_width
    dots = tuple(center + offset * (diameter + gap) for offset in (-1, 0, 1))
    clearances = (
        dots[0] - radius - left,
        dots[1] - dots[0] - diameter,
        dots[2] - dots[1] - diameter,
        right - dots[2] - radius,
    )
    assert all(isclose(value, gap, rel_tol=1e-9, abs_tol=1e-9) for value in clearances)
    return left, right, dots


def position_ellipsis(group, center, y):
    """Position existing SVG dots without depending on font metrics."""
    diameter = float(group.get("data-dot-diameter"))
    gap = float(group.get("data-dot-gap"))
    left, right, dots = ellipsis_geometry(center, diameter, gap)
    for name, value in (
        ("center-x", center),
        ("left", left),
        ("right", right),
        ("y", y),
    ):
        group.set(f"data-{name}", f"{value:.10g}")
    for node, x in zip(group, dots, strict=True):
        node.set("cx", f"{x:.10g}")
        node.set("cy", f"{y:.10g}")


def draw_ellipsis(parent, center, y, diameter, gap, *, key, color="#161616"):
    group = element(parent, "g", id=key, data_dot_diameter=diameter, data_dot_gap=gap)
    for _ in range(3):
        element(group, "circle", r=diameter / 2, fill=color)
    position_ellipsis(group, center, y)
    return group
