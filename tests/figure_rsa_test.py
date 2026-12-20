"""Check the analysis convention and the actual matrix colors in Figure 8."""

from base64 import b64decode
from io import BytesIO
from unittest import TestCase
import tomllib

import matplotlib as mpl
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from src.config import RESOURCES_ROOT
from src.rsa.pre import TimeRDM, RDM_TIMES_MS, example_indices
from src.viz.paper_figures import FIGURE_RESOURCES
from src.viz.paper_figures.build import FIGURES, PANELS, build_svg
from src.viz.paper_figures.layout import ink_bounds
from src.viz.paper_figures.rsa import build_rsa, load_curves
from src.viz.paper_figures.svg import XLINK


class TestPaperRDM(TestCase):
    def test_oblique_rois_and_rdm_alignment(self):
        config = tomllib.loads((FIGURE_RESOURCES / "figure_style.toml").read_text())
        style = config["default"] | {
            "layout": config["layout"],
            "typography": config["typography"],
        }
        fig = build_svg("fig8", style, generated=None)
        legend = fig.find(".//*[@id='rdm-legend']")
        self.assertIn("Dissimilarity", list(legend.itertext()))

        def box(*ids):
            return ink_bounds(fig, ids, dpi=508)

        self.assertIsNone(fig.find(".//*[@id='ventral-left']"))
        scales = []
        for view in ("lateral", "medial"):
            left = fig.find(f".//*[@id='{view}-left']")
            right = fig.find(f".//*[@id='{view}-right']")
            self.assertNotEqual(
                left.get(f"{{{XLINK}}}href"), right.get(f"{{{XLINK}}}href")
            )
            for image in (left, right):
                raw = b64decode(image.get(f"{{{XLINK}}}href").split(",", 1)[1])
                with Image.open(BytesIO(raw)) as im:
                    scales.extend(
                        [
                            float(image.get("width")) / im.width,
                            float(image.get("height")) / im.height,
                        ]
                    )
            self.assertLess(box(view + "-left")[2], box(view + "-right")[0])
        self.assertAlmostEqual(min(scales), max(scales), places=6)
        self.assertAlmostEqual(
            box("rdm-legend")[3], box("medial-left", "medial-right")[3], delta=0.1
        )
        self.assertAlmostEqual(
            box("lateral-left", "lateral-right")[1], box("early-rdm")[1], delta=0.12
        )
        a, b = box("roi-reference"), box("example-rdms")
        self.assertAlmostEqual(a[0], b[0], delta=0.15)
        self.assertAlmostEqual(a[2], b[2], delta=0.15)
        self.assertAlmostEqual(b[1] - a[3], style["layout"]["panel_gap_mm"], delta=1)
        self.assertAlmostEqual(
            box("rdm-example-x-axis")[3], box("rsa-eeg-x-axis")[3], delta=0.1
        )
        self.assertAlmostEqual(
            box("rdm-250ms")[1], box("rsa-eeg-y-axis")[1], delta=0.35
        )
        nodes = [fig.find(f".//*[@id='{name}-rdm']") for name in ("early", "lateral")]
        nodes.extend(
            fig.find(f".//*[@id='rdm-{time}-{modality}']/{{*}}image")
            for time in RDM_TIMES_MS
            for modality in ("meg", "eeg")
        )
        self.assertEqual(
            len({node.get(k) for node in nodes for k in ("width", "height")}), 1
        )

    def test_negative_pearson_preserves_spearman(self):
        x = np.random.default_rng(48).normal(size=(20, 11, 3))
        new = TimeRDM.compute(x)
        old = TimeRDM.compute(x, metric="correlation")
        np.testing.assert_allclose(new, old - 1, atol=1e-14)
        self.assertTrue(np.isnan(np.diagonal(new, axis1=1, axis2=2)).all())
        pair = np.tril_indices(20, -1)
        self.assertAlmostEqual(
            spearmanr(new[0][pair], new[1][pair]).statistic,
            spearmanr(old[0][pair], old[1][pair]).statistic,
        )

    def test_indices_include_prestimulus_and_use_actual_rate(self):
        for fs in (200, 250):
            times = np.arange(-fs // 10, 2 * fs + 1) / fs
            indices = example_indices(times)
            np.testing.assert_allclose(
                times[indices] * 1000, [250, 500, 750], atol=500 / fs, rtol=0
            )
        with self.assertRaises(ValueError):
            example_indices(times[:100])

    def test_archive_matches_time_courses_and_color_scale(self):
        self.assertEqual(FIGURES[-1], "fig8")
        self.assertEqual([len(PANELS[f"fig{i}"]) for i in (6, 7, 8)], [2, 2, 3])
        config = tomllib.loads((FIGURE_RESOURCES / "figure_style.toml").read_text())
        table = FIGURE_RESOURCES / "archived-rsa-250hz.csv"
        curves = load_curves(table)
        fig = build_rsa(
            config["default"]
            | {"layout": config["layout"], "typography": config["typography"]},
            table,
        )
        axis = fig.find(".//*[@id='rdm-example-x-axis']")
        self.assertEqual(axis.get("d").count("M"), 1)
        self.assertEqual(len(fig.xpath("//*[starts-with(@id, 'rdm-ellipsis-')]")), 2)
        pairs = np.tril_indices(180, -1)

        def check_cells(node, matrix):
            raw = b64decode(node.get(f"{{{XLINK}}}href").split(",", 1)[1])
            with Image.open(BytesIO(raw)) as im:
                self.assertEqual(im.size, (1080, 1080))
                seen = np.asarray(im.resize(matrix.shape, Image.Resampling.NEAREST))
            expected = mpl.colormaps["RdBu_r"]((matrix[pairs] + 1) / 2, bytes=True)
            np.testing.assert_array_equal(seen[pairs], expected)

        with (
            np.load(RESOURCES_ROOT / "fmri-rdms.npz") as fmri,
            np.load(FIGURE_RESOURCES / "archived-rdms-250hz.npz") as eeg_meg,
        ):
            np.testing.assert_array_equal(fmri["order"], eeg_meg["class_order"])
            for roi, name in (("EV", "early"), ("LS", "lateral")):
                check_cells(fig.find(f".//*[@id='{name}-rdm']"), fmri[roi])
            np.testing.assert_array_equal(eeg_meg["times_ms"], [248, 500, 748])
            for idx, ms in enumerate(RDM_TIMES_MS):
                label = fig.find(f".//*[@id='rdm-time-label-{idx + 1}']")
                self.assertEqual(label.text, str(ms))
                example = fig.find(f".//*[@id='rdm-example-{idx + 1}']")
                self.assertEqual(
                    int(example.get("data-sample-ms")), eeg_meg["times_ms"][idx]
                )
            for modality in ("meg", "eeg"):
                for idx, ms in enumerate(RDM_TIMES_MS):
                    matrix = eeg_meg[modality][idx]
                    check_cells(
                        fig.find(f".//*[@id='rdm-{ms}-{modality}']/{{*}}image"), matrix
                    )
                    for roi in ("EV", "LS"):
                        rho = spearmanr(matrix[pairs], fmri[roi][pairs]).statistic
                        archived = next(
                            r
                            for t, r, *_ in curves[modality, roi]
                            if t == eeg_meg["times_ms"][idx]
                        )
                        self.assertAlmostEqual(rho, archived, delta=1e-6)
