"""Render, package, and export the HAD-MEEG manuscript figures."""

import fcntl
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from string import ascii_lowercase
from tempfile import TemporaryDirectory

import pymupdf
from lxml import etree as ET

from src.config import PROJECT_ROOT, RESOURCES_ROOT, DataConfig
from src.rsa.fusion import CURVE_FILE

from . import FIGURE_RESOURCES, QUALITY_FIGURES, example_recordings, meg_ica_inputs
from .bids_tree import build_bids_tree
from .layout import (
    PANEL_COLUMNS,
    align_svg_y_axes,
    ink_bounds,
    pack_panels,
    select_svg_elements,
)
from .overview import build_overview, build_taxonomy
from .panels import compose
from .rsa import build_rsa
from .typography import normalize_typography
from .workflow import build_workflow

FIGURES = tuple(f"fig{number}" for number in range(1, 9))
DATA_FIGURES = {"fig4"}
COMBINED_PDF = "all_figs.pdf"
# Panel order follows the letter labels, independent of the assembled layout.
PANELS = {
    "fig4": ("psd", "ica"),
    "fig5": ("dataset-root", "raw-recordings", "derivatives-and-stimuli"),
    **{name: PANEL_COLUMNS[name][0] for name in QUALITY_FIGURES},
    "fig8": ("roi-reference", "example-rdms", "rsa"),
}
A4_LANDSCAPE_PT = (297 * 72 / 25.4, 210 * 72 / 25.4)


def check_inputs(config, figures):
    missing = []
    if "fig4" in figures:
        for raw, preprocessed in example_recordings(config):
            if not raw.fpath.exists():
                missing.append(f"Figure 4 raw: {raw.fpath}")
            if not preprocessed.is_file():
                missing.append(f"Figure 4 preprocessed: {preprocessed}")
            if raw.datatype == "meg":
                for path in meg_ica_inputs(raw, preprocessed):
                    if not path.is_file():
                        missing.append(f"Figure 4b MEG derivative: {path}")

    if missing:
        raise FileNotFoundError("Missing figure inputs:\n  " + "\n  ".join(missing))


def refresh_panels(
    config, generated, figures, styles, *, quality_data_dir=None, recompute=False
):
    env = os.environ | (
        {
            "MEEG_BIDS_ROOT": str(config.bids_root.resolve()),
            "MEEG_DERIVATIVES_ROOT": str(config.derivatives_root.resolve()),
            "MEEG_RESULTS_ROOT": str(generated),
            "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if config is not None
        else {}
    )
    scripts = {
        "fig4": (("step-3a_prepshow-fline.py",), ("step-3b_prepshow-ica.py",)),
    }
    if recompute:
        if QUALITY_FIGURES.intersection(figures):
            # Both quality figures use the same tables. Compute them only once.
            first = next(name for name in figures if name in QUALITY_FIGURES)
            scripts[first] = (("step-4d_evoked-response.py", "--quality-data"),)
            quality_data_dir = generated / "quality-data"
        scripts["fig8"] = (
            ("step-2b_make_evokeds.py", "--group-only"),
            ("step-5b_rsa-corr.py", "--figure-8"),
        )
    for figure in figures:
        for script, *arguments in scripts.get(figure, ()):
            subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "scripts" / script), *arguments],
                cwd=PROJECT_ROOT,
                env=env,
                check=True,
            )

    if QUALITY_FIGURES.intersection(figures):
        import matplotlib

        matplotlib.use("Agg")
        from .quality import render_quality

        style = styles["default"] | styles["quality"]
        style["layout"], style["typography"] = styles["layout"], styles["typography"]
        render_quality(config, generated, style=style, source_dir=quality_data_dir)


def build_svg(name, style, generated, *, rsa_data_dir=None):
    class_table = RESOURCES_ROOT / "had-class.csv"
    if name == "fig1":
        root = build_overview(style, class_table)
    elif name == "fig2":
        root = build_taxonomy(style, class_table)
    elif name == "fig3":
        root = build_workflow(style)
    elif name == "fig5":
        root = build_bids_tree(style)
    elif name == "fig8":
        root = build_rsa(style, (rsa_data_dir or FIGURE_RESOURCES) / CURVE_FILE)
    else:
        root = compose(style, name, generated)
    normalize_typography(root, name, style, style["typography"])
    align_svg_y_axes(root, style)
    pack_panels(root, name, style)
    fit_to_ink(root, style["layout"]["export_margin_mm"], keep_width=True)
    return root


def fit_to_ink(root, margin, *, keep_width):
    """Fit the SVG viewport to visible marks, preserving the drawing's aspect ratio."""
    width = float(root.get("width").removesuffix("mm"))
    if not 0 <= 2 * margin < width:
        raise ValueError(
            "export_margin_mm must be non-negative and less than half the width."
        )
    x, y, view_width, _ = map(float, root.get("viewBox").split())
    units = view_width / width
    # Measure after layout, including all text and strokes, at 0.05 mm per pixel.
    left, top, right, bottom = ink_bounds(root, dpi=508)
    ink_width = right - left
    # Standalone panels inherit the main figure's scale instead of filling A4 again.
    scale = (width - 2 * margin) / ink_width if keep_width else 1.0
    width_mm = width if keep_width else ink_width + 2 * margin
    height_mm = (bottom - top) * scale + 2 * margin
    pad = margin / scale
    bounds = (
        x + (left - pad) * units,
        y + (top - pad) * units,
        width_mm * units / scale,
        height_mm * units / scale,
    )
    root.set("viewBox", " ".join(f"{n:.12g}" for n in bounds))
    root.set("width", f"{width_mm:.12g}mm")
    root.set("height", f"{height_mm:.12g}mm")


def extract_panel(root, key, margin):
    """Keep the panel and its letter at the scale used in the full figure."""
    output = select_svg_elements(root, (key, f"letter-{key}"))
    fit_to_ink(output, margin, keep_width=False)
    return output


def export_svg(root, stem, dpi, *, tiff_dpi):
    svg, pdf, png = (
        stem.with_suffix(extension) for extension in (".svg", ".pdf", ".png")
    )
    svg.write_bytes(ET.tostring(root, xml_declaration=True, encoding="utf-8"))
    subprocess.run(
        ["rsvg-convert", "--format=pdf", "--output", str(pdf), str(svg)],
        env=os.environ | {"SOURCE_DATE_EPOCH": "0"},
        check=True,
    )
    with pymupdf.open(pdf) as document:
        page = document[0]
        page.get_pixmap(dpi=dpi, alpha=True).save(png)
        page.get_pixmap(dpi=tiff_dpi, colorspace=pymupdf.csRGB).pil_save(
            stem.with_suffix(".tiff"), compression="tiff_lzw"
        )


def combine_pdfs(directory):
    width, height = A4_LANDSCAPE_PT
    with pymupdf.open() as merged:
        for name in FIGURES:
            with pymupdf.open(directory / name / f"{name}.pdf") as source:
                # The preview fits tall figures on A4 without changing their exports.
                page = merged.new_page(width=width, height=height)
                page.show_pdf_page(page.rect, source, 0, keep_proportion=True)
        merged.set_toc([[1, f"Figure {i}", i] for i, _ in enumerate(FIGURES, 1)])
        merged.set_metadata({"title": "HAD-MEEG Figures"})
        merged.save(directory / COMBINED_PDF, garbage=4, deflate=True)


def make_figures(
    output,
    *,
    bids_root=None,
    derivatives_root=None,
    figures=FIGURES,
    quality_data_dir=None,
    rsa_data_dir=None,
    recompute=False,
):
    """Build selected figures in a staging directory before updating the results."""
    requested = set(figures)
    if not requested or requested - set(FIGURES):
        raise ValueError(f"Select one or more of: {', '.join(FIGURES)}.")
    figures = tuple(name for name in FIGURES if name in requested)
    complete = figures == FIGURES
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    styles = tomllib.loads((FIGURE_RESOURCES / "figure_style.toml").read_text())
    with TemporaryDirectory(
        prefix=".had-meeg-figures-", dir=output.parent
    ) as temporary:
        work = Path(temporary)
        generated, exports = work / "analysis", work / "export"
        config = None
        needs_data = requested & DATA_FIGURES or (
            recompute and requested & (QUALITY_FIGURES | {"fig8"})
        )
        if needs_data:
            dataset = {}
            if bids_root is not None:
                dataset.update(
                    bids_root=bids_root, derivatives_root=bids_root / "derivatives"
                )
            if derivatives_root is not None:
                dataset["derivatives_root"] = derivatives_root
            config = DataConfig(results_root=generated, **dataset)
            check_inputs(config, figures)
        if needs_data or requested & QUALITY_FIGURES:
            refresh_panels(
                config,
                generated,
                figures,
                styles,
                quality_data_dir=quality_data_dir,
                recompute=recompute,
            )
        if recompute:
            rsa_data_dir = generated / "rsa" / "figure8"
        for name in figures:
            directory = exports / name
            directory.mkdir(parents=True)
            section = "quality" if name in QUALITY_FIGURES else name
            style = styles["default"] | styles.get(section, {})
            style["layout"], style["typography"] = (
                styles["layout"],
                styles["typography"],
            )
            figure = build_svg(name, style, generated, rsa_data_dir=rsa_data_dir)
            dpi = style["png_dpi"]
            tiff_dpi = style["tiff_dpi"]
            export_svg(figure, directory / name, dpi, tiff_dpi=tiff_dpi)
            for index, key in enumerate(PANELS.get(name, ())):
                letter = ascii_lowercase[index]
                export_svg(
                    extract_panel(figure, key, style["layout"]["export_margin_mm"]),
                    directory / f"{name}-{letter}",
                    dpi,
                    tiff_dpi=tiff_dpi,
                )
            if name in QUALITY_FIGURES:
                (directory / "source-data.json").write_bytes(
                    (generated / "quality-source.json").read_bytes()
                )
            print(f"Rendered {name}.", flush=True)
        if complete:
            combine_pdfs(exports)

        output.mkdir(exist_ok=True)
        destination = os.open(output, os.O_RDONLY)
        try:
            fcntl.flock(destination, fcntl.LOCK_EX)
            for name in figures:
                (output / name).mkdir(exist_ok=True)
                for artifact in (exports / name).iterdir():
                    artifact.replace(output / name / artifact.name)
                # Retire only the former generated panel exports after a successful rebuild.
                retired = {"fig6": ("c", "d"), "fig7": ("c",)}
                for letter in retired.get(name, ()):
                    for suffix in ("svg", "pdf", "png", "tiff"):
                        (output / name / f"{name}-{letter}.{suffix}").unlink(
                            missing_ok=True
                        )
            if complete:
                (exports / COMBINED_PDF).replace(output / COMBINED_PDF)
        finally:
            os.close(destination)
    return output / COMBINED_PDF if complete else None
