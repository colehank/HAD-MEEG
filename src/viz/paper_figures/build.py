"""Render, package, and export the HAD-MEEG manuscript figures."""

import fcntl
import os
import subprocess
import sys
import tomllib
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
from lxml import etree as ET

from src.config import PROJECT_ROOT, RESOURCES_ROOT, DataConfig

from . import FIGURE_RESOURCES, ICA_EXAMPLE, PSD_EXAMPLE, example_recordings
from .bids_tree import build_bids_tree
from .layout import align_svg_y_axes, ink_bounds, pack_panels, select_svg_elements
from .overview import build_overview, build_taxonomy
from .panels import compose
from .rsa import build_rsa
from .typography import normalize_typography
from .workflow import build_workflow

FIGURES = tuple(f"fig{number}" for number in range(1, 8))
DATA_FIGURES = {"fig4", "fig6"}
COMBINED_PDF = "all_figs.pdf"
# Panel order follows the a/b/c labels, independent of the assembled layout.
PANELS = {
    "fig4": ("psd", "ica"),
    "fig5": ("dataset-root", "raw-recordings", "derivatives-and-stimuli"),
    "fig6": ("quality-subfigure_1", "quality-subfigure_2", "quality-subfigure_3"),
    "fig7": ("roi-reference", "example-rdms", "rsa"),
}
A4_LANDSCAPE_PT = (297 * 72 / 25.4, 210 * 72 / 25.4)


def check_inputs(config, figures):
    missing = []
    if "fig4" in figures:
        for example in (PSD_EXAMPLE, ICA_EXAMPLE):
            for raw, preprocessed in example_recordings(config, example):
                if not raw.fpath.exists():
                    missing.append(f"Figure 4 raw: {raw.fpath}")
                if not preprocessed.is_file():
                    missing.append(f"Figure 4 preprocessed: {preprocessed}")

    if "fig6" in figures:
        expected = import_module("scripts.step-4d_evoked-response").EXPECTED_SUBJECTS
        accuracy = import_module("scripts.step-4b_basic-accuracy")
        event_dir = config.derivatives_root / "detailed_events"
        epoch_dir = config.derivatives_root / "epochs"
        event_files = accuracy.get_files(event_dir)
        recordings = config.source_bids_list
        meg_runs = {(bp.subject, bp.run) for bp in recordings if bp.datatype == "meg"}
        eeg_subjects = {bp.subject for bp in recordings if bp.datatype == "eeg"}
        for modality, identifiers in expected.items():
            for identifier in sorted(identifiers):
                subject = identifier.removeprefix("sub-")
                if not (epoch_dir / f"{identifier}_epo_{modality}.fif").is_file():
                    missing.append(
                        f"Figure 6c epochs: {epoch_dir / f'{identifier}_epo_{modality}.fif'}"
                    )
                if modality == "meg":
                    absent = [
                        f"{run:02d}"
                        for run in range(1, 9)
                        if (subject, f"{run:02d}") not in meg_runs
                    ]
                    if absent:
                        missing.append(
                            f"Figure 6b raw MEG: {identifier}, runs {', '.join(absent)}"
                        )
                elif subject not in eeg_subjects:
                    missing.append(f"Figure 6a/b EEG recording index: {identifier}")
        for identifier in sorted(set.union(*expected.values())):
            if identifier.removeprefix("sub-") not in event_files:
                missing.append(
                    f"Figure 6a events: {event_dir / f'{identifier}_events.tsv'}"
                )

    if missing:
        raise FileNotFoundError("Missing figure inputs:\n  " + "\n  ".join(missing))


def refresh_panels(config, generated, figures):
    env = os.environ | {
        "MEEG_BIDS_ROOT": str(config.bids_root.resolve()),
        "MEEG_DERIVATIVES_ROOT": str(config.derivatives_root.resolve()),
        "MEEG_RESULTS_ROOT": str(generated),
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    scripts = {
        "fig4": (("step-3a_prepshow-fline.py",), ("step-3b_prepshow-ica.py",)),
        "fig6": (("step-4d_evoked-response.py", "--scores-only"),),
    }
    for figure in figures:
        for script, *arguments in scripts.get(figure, ()):
            subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "scripts" / script), *arguments],
                cwd=PROJECT_ROOT,
                env=env,
                check=True,
            )

    if "fig6" in figures:
        import matplotlib

        matplotlib.use("Agg")
        from .quality import render_quality

        render_quality(config, generated)


def build_svg(name, style, generated, *, standalone_panels=False):
    class_table = RESOURCES_ROOT / "had-class.csv"
    if name == "fig1":
        root = build_overview(style, class_table)
    elif name == "fig2":
        root = build_taxonomy(style, class_table)
    elif name == "fig3":
        root = build_workflow(style)
    elif name == "fig5":
        root = build_bids_tree(style)
    elif name == "fig7":
        root = build_rsa(style, FIGURE_RESOURCES / "archived-rsa-200hz.csv")
    else:
        root = compose(style, name, generated, standalone_panels=standalone_panels)
    normalize_typography(root, name, style, style["typography"])
    align_svg_y_axes(root, style)
    pack_panels(root, name, style)
    return root


def extract_panel(root, key):
    """Export a panel at its assembled size, with its letter and a small margin."""
    keys = (key, f"letter-{key}")
    left, top, right, bottom = ink_bounds(root, keys)
    output = select_svg_elements(root, keys)
    width = float(root.get("width").removesuffix("mm"))
    height = float(root.get("height").removesuffix("mm"))
    x, y, drawing_width, _ = map(float, root.get("viewBox").split())
    scale = drawing_width / width
    margin = 2
    left, top = max(0, left - margin), max(0, top - margin)
    right, bottom = min(width, right + margin), min(height, bottom + margin)
    panel_width, panel_height = right - left, bottom - top
    bounds = (
        x + left * scale,
        y + top * scale,
        panel_width * scale,
        panel_height * scale,
    )
    output.set("viewBox", " ".join(f"{number:.8g}" for number in bounds))
    output.set("width", f"{panel_width:.8g}mm")
    output.set("height", f"{panel_height:.8g}mm")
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
                box = source[0].rect
                if box.width > width + 0.01 or box.height > height + 0.01:
                    raise ValueError(f"{name} exceeds landscape A4.")
                x, y = (width - box.width) / 2, (height - box.height) / 2
                page = merged.new_page(width=width, height=height)
                page.show_pdf_page(
                    pymupdf.Rect(x, y, x + box.width, y + box.height), source, 0
                )
        merged.set_toc([[1, f"Figure {i}", i] for i, _ in enumerate(FIGURES, 1)])
        merged.set_metadata({"title": "HAD-MEEG Figures"})
        merged.save(directory / COMBINED_PDF, garbage=4, deflate=True)


def make_figures(output, *, bids_root=None, derivatives_root=None, figures=FIGURES):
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
        if requested & DATA_FIGURES:
            dataset = {}
            if bids_root is not None:
                dataset.update(
                    bids_root=bids_root, derivatives_root=bids_root / "derivatives"
                )
            if derivatives_root is not None:
                dataset["derivatives_root"] = derivatives_root
            config = DataConfig(results_root=generated, **dataset)
            check_inputs(config, figures)
            refresh_panels(config, generated, figures)
        for name in figures:
            directory = exports / name
            directory.mkdir(parents=True)
            style = styles["default"] | styles.get(name, {})
            style["layout"], style["typography"] = (
                styles["layout"],
                styles["typography"],
            )
            figure = build_svg(name, style, generated)
            dpi = style["png_dpi"]
            tiff_dpi = style["tiff_dpi"]
            export_svg(figure, directory / name, dpi, tiff_dpi=tiff_dpi)
            panel_source = (
                build_svg(name, style, generated, standalone_panels=True)
                if name == "fig6"
                else figure
            )
            for index, key in enumerate(PANELS.get(name, ())):
                letter = "abc"[index]
                export_svg(
                    extract_panel(panel_source, key),
                    directory / f"{name}-{letter}",
                    dpi,
                    tiff_dpi=tiff_dpi,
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
            if complete:
                (exports / COMBINED_PDF).replace(output / COMBINED_PDF)
        finally:
            os.close(destination)
    return output / COMBINED_PDF if complete else None
