"""Mark the lower tail of each participant and modality's split violin."""

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle


def mark_violin_minima(ax, scores):
    groups = scores.groupby(["subject", "modality"])["pearson_r"]
    bodies = [item for item in ax.collections if isinstance(item, PolyCollection)]
    plotted = set()
    for body in bodies:
        vertices = body.get_paths()[0].vertices
        left, right = vertices[:, 0].min(), vertices[:, 0].max()
        subject = round((left + right) / 2)
        if np.isclose(right, subject):
            modality, side = "MEG", -1
        elif np.isclose(left, subject):
            modality, side = "EEG", 1
        else:
            raise ValueError(
                f"Could not identify split violin at participant {subject}."
            )

        key = (subject, modality)
        if key in plotted:
            raise ValueError(f"Duplicate violin for {key}.")
        plotted.add(key)
        observations = groups.get_group(key)
        boundary = observations.quantile(0.05)
        # Clip the displayed density after plotting it and the box from all observations.
        body.set_clip_path(
            Rectangle(
                (subject - 0.5, boundary),
                1,
                ax.get_ylim()[1] - boundary,
                transform=ax.transData,
            )
        )
        ax.scatter(
            subject + side * 0.13,
            observations.min(),
            s=11,
            facecolors="none",
            edgecolors=body.get_facecolor()[0],
            linewidths=0.85,
            zorder=3,
        )
    if plotted != groups.groups.keys():
        raise ValueError("Expected one half violin for every participant and modality.")
