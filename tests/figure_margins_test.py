from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pymupdf
from PIL import Image

from src.viz.paper_figures.bids_tree import TREE, build_bids_tree
from src.viz.paper_figures.build import (
    A4_LANDSCAPE_PT,
    COMBINED_PDF,
    FIGURES,
    combine_pdfs,
    export_svg,
    extract_panel,
    fit_to_ink,
)
from src.viz.paper_figures.ellipsis import draw_ellipsis, position_ellipsis
from src.viz.paper_figures.layout import ink_bounds
from src.viz.paper_figures.svg import canvas, element


class TestFigureExport(TestCase):
    def test_omitted_directory_entries_use_three_dots_in_the_label_column(self):
        root = build_bids_tree({"width_mm": 297, "font": "Helvetica"})
        omissions = root.xpath("//*[contains(@id, '-ellipsis-')]")
        self.assertEqual(len(omissions), 9)
        for group in omissions:
            branch = root.find(f".//*[@id='{group.get('data-line-id')}']")
            start, length = branch.get("d")[1:].split(" h")
            x, y = map(float, start.split(","))
            dots = group.xpath("./*[local-name()='circle']")
            self.assertEqual(len(dots), 3)
            first = x + float(length) + TREE["label_gap"]
            for i, dot in enumerate(dots):
                self.assertAlmostEqual(float(dot.get("cy")), y)
                self.assertAlmostEqual(
                    float(dot.get("cx")) - float(dot.get("r")),
                    first + i * TREE["dot_spacing"],
                )

    def test_continuation_dashes_keep_four_clear_gaps_after_repositioning(self):
        root = canvas(200, 100, 100, "Helvetica")
        group = draw_ellipsis(root, 25, 5, 3.8, 2.2, width=0.8, key="continuation")
        position_ellipsis(group, 75, 20)
        self.assertEqual(len(group), 3)
        edge = float(group.get("data-left"))
        for line in group:
            self.assertEqual(line.get("stroke-linecap"), "butt")
            self.assertEqual(float(line.get("stroke-width")), 0.8)
            self.assertEqual(float(line.get("y1")), 20)
            self.assertEqual(float(line.get("y2")), 20)
            start, end = float(line.get("x1")), float(line.get("x2"))
            self.assertAlmostEqual(start - edge, 2.2)
            self.assertAlmostEqual(end - start, 3.8)
            edge = end
        self.assertAlmostEqual(float(group.get("data-right")) - edge, 2.2)
        self.assertAlmostEqual(
            (float(group[1].get("x1")) + float(group[1].get("x2"))) / 2, 75
        )

    def test_fixed_width_and_panel_scale_with_offset_viewbox(self):
        root = canvas(200, 100, 100, "Helvetica")
        root.set("viewBox", "-10 4 200 100")
        element(root, "rect", id="letter-a", x=20, y=14, width=4, height=4)
        element(root, "rect", id="a", x=30, y=24, width=80, height=40)
        element(root, "rect", id="b", x=130, y=30, width=10, height=10)
        fit_to_ink(root, 0.5, keep_width=True)
        original = root.get("viewBox")
        panel = extract_panel(root, "a", 0.5)
        self.assertEqual(root.get("viewBox"), original)
        self.assertIsNotNone(panel.find(".//*[@id='letter-a']"))
        self.assertIsNone(panel.find(".//*[@id='b']"))
        for drawing, width in ((root, 100), (panel, 1 + 99 * 45 / 60)):
            w = float(drawing.get("width").removesuffix("mm"))
            h = float(drawing.get("height").removesuffix("mm"))
            self.assertAlmostEqual(w, width, delta=0.2)
            self.assertAlmostEqual(h, 1 + 99 * 25 / 60, delta=0.2)
            left, top, right, bottom = ink_bounds(drawing)
            for edge in (left, top, w - right, h - bottom):
                self.assertAlmostEqual(edge, 0.5, delta=0.11)

    def test_invalid_margin_or_empty_drawing(self):
        root = canvas(100, 100, 100, "Helvetica")
        for margin in (-1, 50, 51):
            with self.assertRaisesRegex(ValueError, "export_margin_mm"):
                fit_to_ink(root, margin, keep_width=True)
        with self.assertRaisesRegex(ValueError, "empty"):
            fit_to_ink(root, 0.5, keep_width=True)

    def test_tiff_width_resolution_and_compression(self):
        root = canvas(297, 20, 297, "Helvetica")
        element(root, "rect", x=7, y=5, width=283, height=10)
        fit_to_ink(root, 0.5, keep_width=True)
        with TemporaryDirectory() as tmp:
            stem = Path(tmp) / "figure"
            export_svg(root, stem, 330, tiff_dpi=600)
            with Image.open(stem.with_suffix(".tiff")) as im:
                self.assertEqual(im.width, 7016)
                self.assertEqual(im.mode, "RGB")
                self.assertEqual(im.info["dpi"], (600, 600))
                self.assertEqual(im.info["compression"], "tiff_lzw")

    def test_a4_preview_preserves_vector_text_on_tall_and_wide_pages(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for i, name in enumerate(FIGURES):
                (directory / name).mkdir()
                with pymupdf.open() as doc:
                    height = 820 if i % 2 else 300
                    page = doc.new_page(width=A4_LANDSCAPE_PT[0], height=height)
                    page.insert_text((10, 20), name)
                    page.insert_text((760, height - 10), "bottom")
                    doc.save(directory / name / f"{name}.pdf")
            combine_pdfs(directory)
            with pymupdf.open(directory / COMBINED_PDF) as doc:
                self.assertEqual(len(doc.get_toc()), len(FIGURES))
                for i, name in enumerate(FIGURES):
                    self.assertAlmostEqual(
                        doc[i].rect.width, A4_LANDSCAPE_PT[0], places=3
                    )
                    self.assertAlmostEqual(
                        doc[i].rect.height, A4_LANDSCAPE_PT[1], places=3
                    )
                    self.assertEqual(doc[i].get_text().split(), [name, "bottom"])
