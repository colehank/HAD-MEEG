"""Regression tests for the analyses used in Figures 7 and 8."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import TestCase

import mne
import numpy as np
import pandas as pd
from joblib import load
from scipy.stats import spearmanr

from src.evo.group import average_by_category
from src.evo.snr import evoked_snr
from src.rsa.fusion import CURVE_FILE, RDM_FILE, PairBootstrap, class_features
from src.viz.paper_figures import FIGURE_RESOURCES
from src.viz.paper_figures.rsa import load_inputs


def save_epochs(root, subject, channels, data):
    info = mne.create_info(channels, 250, "mag")
    transform = np.eye(4)
    transform[0, 3] = subject / 100
    info["dev_head_t"] = mne.transforms.Transform("meg", "head", transform)
    meta = pd.DataFrame(
        {
            "class_id": [1] * len(data),
            "class_name": "walking",
            "subject": subject,
            "session": "meg",
        }
    )
    epochs = mne.EpochsArray(
        np.asarray(data, dtype=float), info, metadata=meta, verbose=False
    )
    path = root / f"sub-{subject:02d}_epo_meg.fif"
    epochs.save(path, verbose="ERROR")
    return path


class TestFigureInputs(TestCase):
    def test_channel_pooling_preserves_runs_and_weights_trials(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first = save_epochs(
                root, 1, ["A", "B"], [[[1, 2], [3, 4]], [[4, 5], [6, 7]]]
            )
            second = save_epochs(root, 2, ["B", "A"], [[[9, 10], [7, 8]]])
            result = average_by_category([second, first], subject_dir=root)
            self.assertEqual(result[0].ch_names, ["A", "B"])
            self.assertIsNone(result[0].info["dev_head_t"])
            self.assertEqual(result.metadata.n_avg.tolist(), [3])
            np.testing.assert_allclose(
                class_features(result, ["walking"]), [[[4, 5], [6, 7]]]
            )
            individual = load(root / "sub-02_evo_meg.pkl")
            self.assertAlmostEqual(
                individual[0].info["dev_head_t"]["trans"][0, 3], 0.02
            )
            np.testing.assert_array_equal(individual[0].data, [[9, 10], [7, 8]])
            with self.assertRaisesRegex(ValueError, "category"):
                class_features(result, ["running"])
            third = save_epochs(root, 3, ["A", "C"], [[[1, 2], [3, 4]]])
            with self.assertRaisesRegex(ValueError, "Channel names"):
                average_by_category([first, third])

    def test_snr_reuses_the_same_baseline_and_includes_window_endpoints(self):
        times = np.arange(-100, 2001, 4)
        signal = np.stack([times, times * 3])
        intervals = [(0, 500), (500, 1000), (0, 2000)]
        sd, rms, db = evoked_snr(signal, times, intervals)
        np.testing.assert_allclose(sd, signal[:, :26].std(axis=1))
        for i, window in enumerate([slice(25, 151), slice(150, 276), slice(25, 526)]):
            expected = np.sqrt(np.mean(signal[:, window] ** 2, axis=1))
            np.testing.assert_allclose(rms[i], expected)
            np.testing.assert_allclose(db[i], 20 * np.log10(expected / sd))
        np.testing.assert_allclose(db[:, 0], db[:, 1])

    def test_pair_bootstrap_matches_explicit_resampling_including_ties(self):
        rng = np.random.default_rng(701)
        x = rng.integers(0, 9, 50)
        refs = np.stack([rng.permutation(len(x)), rng.integers(0, 12, len(x))])
        actual = PairBootstrap(refs, draws=40, seed=991).correlate(x)
        draws = np.random.default_rng(991).integers(len(x), size=(40, len(x)))
        for row, y in zip(actual, refs, strict=True):
            raw = [spearmanr(x[indices], y[indices]).statistic for indices in draws]
            expected = [spearmanr(x, y).statistic, *np.quantile(raw, [0.025, 0.975])]
            np.testing.assert_allclose(row, expected, rtol=0, atol=1e-12)

    def test_custom_curve_file_never_falls_back_to_bundled_matrices(self):
        with TemporaryDirectory() as temp:
            table = Path(temp) / CURVE_FILE
            copyfile(FIGURE_RESOURCES / CURVE_FILE, table)
            with self.assertRaises(FileNotFoundError):
                load_inputs(table)
            copyfile(FIGURE_RESOURCES / RDM_FILE, table.with_name(RDM_FILE))
            curves = pd.read_csv(table)
            curves.loc[curves.ms == 248, "rho"] = 0
            curves.to_csv(table, index=False)
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                load_inputs(table)
