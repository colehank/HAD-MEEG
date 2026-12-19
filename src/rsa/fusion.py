"""Full-sensor fusion of the shared 250 Hz epochs with the fMRI RDMs."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import rankdata

from .pre import RDM_TIMES_MS, TimeRDM, example_indices

SAMPLE_MS = np.arange(-100, 2001, 4)
RDM_FILE = "archived-rdms-250hz.npz"
CURVE_FILE = "archived-rsa-250hz.csv"
ROIS = ("EV", "LS")


def class_features(evokeds, order, picks=None):
    """Validate the category correspondence before ordering by the fMRI labels."""
    names = pd.Index(evokeds.metadata["class_name"])
    if not names.is_unique or not names.sort_values().equals(
        pd.Index(order).sort_values()
    ):
        raise ValueError("Expected one evoked response per fMRI category.")
    evos = list(evokeds)
    indices = names.get_indexer(order)
    if picks is None:
        return np.stack([evos[i].data for i in indices])
    return np.stack([evos[i].data[picks] for i in indices])


class PairBootstrap:
    """Spearman correlations with paired resampling of the lower triangle.

    Use the same draws for all time points, modalities and fMRI regions.
    Multiplicities avoid sorting 1,000 expanded samples per time point.
    """

    def __init__(self, references, *, draws=1000, seed=20261125):
        n = references.shape[1]
        rng = np.random.default_rng(seed)
        self.counts = np.empty((draws, n), dtype=np.int32)
        for row in self.counts:
            row[:] = np.bincount(rng.integers(n, size=n), minlength=n)
        self.weights = [self._unit_ranks(ref) * self.counts for ref in references]
        ranks = rankdata(references, axis=1)
        ranks -= ranks.mean(axis=1, keepdims=True)
        self.references = ranks / np.linalg.norm(ranks, axis=1, keepdims=True)

    def _unit_ranks(self, vector):
        """Return normalized midranks for each draw, in original pair order."""
        order = np.argsort(vector)
        counts = np.take(self.counts, order, axis=1)
        starts = np.r_[0, np.flatnonzero(np.diff(vector[order])) + 1]
        if starts.size != order.size:
            counts = np.add.reduceat(counts, starts, axis=1, dtype=np.int32)
        # Twice the centered midrank of each tie block.
        ranks = counts.cumsum(axis=1, dtype=np.int32)
        ranks *= 2
        ranks -= counts
        ranks -= order.size
        norm = np.sqrt(np.einsum("ij,ij,ij->i", counts, ranks, ranks, dtype=float))
        if np.any(norm == 0):
            raise ValueError("Constant RDM in a bootstrap sample.")
        if starts.size != order.size:
            ranks = np.repeat(ranks, np.diff(np.r_[starts, order.size]), axis=1)
        return np.take(ranks, order.argsort(), axis=1) / norm[:, None]

    def correlate(self, vector):
        ranks = rankdata(vector)
        ranks -= ranks.mean()
        rho = self.references @ (ranks / np.linalg.norm(ranks))
        unit = self._unit_ranks(vector)
        sampled = [np.einsum("ij,ij->i", unit, w) for w in self.weights]
        intervals = np.quantile(sampled, [0.025, 0.975], axis=1)
        return np.column_stack((rho, intervals.T))


def compute_figure_rsa(groups, fmri, output: Path, *, workers=1):
    """Rebuild both Figure 8 inputs and return the full-sensor fusion results."""
    order = fmri["order"]
    tri = np.tril_indices(len(order), -1)
    for mod, channels, trials in (("meg", 273, 21600), ("eeg", 60, 20158)):
        group = groups[mod]
        if mod == "meg" and group[0].info["dev_head_t"] is not None:
            raise ValueError("Expected MEG pooled by channel name. Rerun step 2b.")
        times = group[0].times
        if (
            group[0].info["sfreq"] != 250
            or times.shape != SAMPLE_MS.shape
            or not np.allclose(times, SAMPLE_MS / 1000, rtol=0, atol=1e-9)
        ):
            raise ValueError("Figure 8 requires 250 Hz epochs from −0.1 to 2 s.")
        if (
            len(group[0].ch_names) != channels
            or group.metadata["n_avg"].sum() != trials
        ):
            raise ValueError(
                f"Figure 8 requires {channels} {mod.upper()} channels and {trials} trials."
            )
    refs = np.stack([fmri[roi][tri] for roi in ROIS])
    bootstrap = PairBootstrap(refs)
    indices = example_indices(SAMPLE_MS / 1000)
    examples = dict(
        class_order=order,
        sampling_hz=250,
        times_ms=SAMPLE_MS[indices],
        target_times_ms=RDM_TIMES_MS,
    )
    rows = []
    results = {roi: {} for roi in ROIS}
    for mod in ("meg", "eeg"):
        group = groups[mod]
        features = class_features(group, order)
        examples[f"{mod}_source_sha256"] = sha256(features).hexdigest()
        examples[f"{mod}_source_condition"] = (
            "run01_no_group_mapping" if mod == "meg" else "eeg"
        )
        rdms = TimeRDM.compute(features)
        del features
        examples[mod] = rdms[indices]
        pairs = np.ascontiguousarray(rdms[:, tri[0], tri[1]])
        del rdms
        if not np.isfinite(pairs).all():
            raise ValueError(f"Nonfinite entries in {mod} dissimilarities.")
        values = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, stats in enumerate(pool.map(bootstrap.correlate, pairs)):
                if i % 100 == 0:
                    logger.info("{} sample {}/{}", mod.upper(), i + 1, len(pairs))
                values.append(stats)
                for roi, entry in zip(ROIS, stats, strict=True):
                    rows.append(("all", roi, mod, SAMPLE_MS[i], *entry))
        stats = np.asarray(values)
        for j, roi in enumerate(ROIS):
            results[roi][mod + "_corr"] = stats[:, j, 0]
            results[roi][mod + "_sig"] = stats[:, j, 1:]
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / RDM_FILE, **examples)
    pd.DataFrame(rows, columns="sensors roi modality ms rho lo hi".split()).to_csv(
        output / CURVE_FILE, index=False
    )
    return results
