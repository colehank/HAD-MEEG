"""Pool trials by category and channel name in the released sensor space."""

from pathlib import Path

import mne
import numpy as np
import pandas as pd
from joblib import dump

from .evoked import EvokedSet

CATEGORY_FIELDS = [
    "class_name",
    "raw_superclass_name",
    "superclass_level0",
    "superclass_level1",
    "superclass_level2",
]


def _evokeds(template, totals, counts, labels, *, group):
    info = template.info.copy()
    if group:
        info["subject_info"] = None
    if group and "meg" in template:
        # Each participant retains their own run-01 head position. No transform
        # describes the average across participants in device channel space.
        info["dev_head_t"] = None
    evokeds, rows = [], []
    for key, total in totals.items():
        n = counts[key]
        total /= n
        evokeds.append(
            mne.EvokedArray(
                total,
                info,
                tmin=template.tmin,
                nave=n,
                comment=f"class_id-{key}",
                verbose="ERROR",
            )
        )
        rows.append(dict(n_avg=n, class_id=key, **labels[key]))
    return EvokedSet(evokeds, pd.DataFrame(rows))


def average_by_category(files, *, subject_dir: Path | None = None) -> EvokedSet:
    """Stream participant FIFs and weight each available trial equally.

    Only the order of channels may change. Alignment across runs is already
    complete in step 2a. No interpolation is performed across participants.
    """
    totals, counts, labels = {}, {}, {}
    if subject_dir is not None:
        subject_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(files):
        epochs = mne.read_epochs(path, preload=False, verbose="ERROR")
        if (
            epochs.metadata is None
            or not {"class_id", "class_name"}.issubset(epochs.metadata)
            or epochs.metadata[["class_id", "class_name"]].isna().any().any()
            or epochs.metadata.groupby("class_id").class_name.nunique().ne(1).any()
            or epochs.info["bads"]
        ):
            raise ValueError(f"Expected trial metadata and repaired channels in {path}")
        channel_order = slice(None)
        if not totals:
            template = epochs
        else:
            if set(epochs.ch_names) != set(template.ch_names):
                raise ValueError(f"Channel names differ in {path}")
            if epochs.ch_names != template.ch_names:
                # Reindex each trial without preloading a full participant or
                # changing the order in the participant's own evoked file.
                channel_order = [epochs.ch_names.index(ch) for ch in template.ch_names]
            if (
                list(np.asarray(epochs.get_channel_types())[channel_order])
                != template.get_channel_types()
            ):
                raise ValueError(f"Channel types differ in {path}")
            if not np.array_equal(epochs.times, template.times):
                raise ValueError(f"Time samples differ in {path}")
        meta = epochs.metadata
        fields = [name for name in CATEGORY_FIELDS if name in meta]
        for key, row in meta.groupby("class_id").first().iterrows():
            description = row[fields].to_dict()
            if key in labels and labels[key]["class_name"] != description["class_name"]:
                raise ValueError(f"Inconsistent category {key} in {path}")
            labels[key] = description
        individual, per_class = {}, {}
        for key, trial in zip(meta.class_id, epochs, strict=True):
            if key not in totals:
                totals[key] = np.zeros_like(trial)
                counts[key] = 0
            totals[key] += trial[channel_order]
            counts[key] += 1
            if subject_dir is not None:
                if key not in individual:
                    individual[key] = np.zeros_like(trial)
                    per_class[key] = 0
                individual[key] += trial
                per_class[key] += 1
        if subject_dir is not None:
            participant = meta.iloc[0][["subject", "session"]].to_dict()
            details = {k: participant | labels[k] for k in individual}
            output = subject_dir / (path.stem.replace("_epo_", "_evo_") + ".pkl")
            dump(_evokeds(epochs, individual, per_class, details, group=False), output)
    if not totals:
        raise ValueError("No epochs available for category averaging.")
    return _evokeds(template, totals, counts, labels, group=True)
