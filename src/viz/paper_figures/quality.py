"""Generate the three participant-quality rows on their shared axis."""

from functools import partial
from importlib import import_module
from math import ceil, floor

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator

from .panels import FIGURE6_LABELED_SOURCE, FIGURE6_SOURCE
from .violin_tails import mark_violin_minima

A4_WIDTH_IN = 297 / 25.4
THREE_PANEL_ROW_HEIGHT_IN = 3.14


def plot_figure_6(config, render_panels):
    render_accuracy, render_head, render_reliability = render_panels
    fig = plt.figure(
        figsize=(A4_WIDTH_IN, 3 * THREE_PANEL_ROW_HEIGHT_IN), dpi=300, layout="none"
    )
    a, b, c = fig.subfigures(3, 1, hspace=0)
    render_accuracy(config, panel=a)
    participant_axis = a.axes[0]
    render_head(config, panel=b, sharex=participant_axis)
    render_reliability(config, panel=c, sharex=participant_axis)
    return fig


def plot_sensor_reliability(_config, scores, *, panel=None, sharex=None):
    from src import PlotConfig
    from src.viz.participant_quality import (
        add_modality_legend,
        make_panel_axes,
        plot_participant_violins,
        set_quality_ylabel,
        set_subject_ticks,
        single_modality_labels,
    )

    colors = PlotConfig().colors
    fig, _, ax = make_panel_axes(panel=panel, sharex=sharex)
    plot_participant_violins(
        ax,
        scores,
        x="subject",
        y="pearson_r",
        palette={"MEG": colors["meg"], "EEG": colors["eeg"]},
    )
    ax.axhline(0, color="0.65", lw=0.7, ls="--", zorder=0)
    observed = scores["pearson_r"]
    # Round the measured range outward to 0.05 to keep all sensor scores visible.
    ax.set_ylim(floor(observed.min() * 20) / 20, ceil(observed.max() * 20) / 20)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=18)
    set_quality_ylabel(ax, "Split-half Pearson r")
    meg = set(scores.loc[scores["modality"] == "MEG", "subject"])
    eeg = set(scores.loc[scores["modality"] == "EEG", "subject"])
    set_subject_ticks(ax, modality_labels=single_modality_labels(meg, eeg))
    mark_violin_minima(ax, scores)
    add_modality_legend(ax)
    return fig


def render_quality(config, generated):
    """Render Fig. 6 with separate participant labels for its standalone panels."""
    accuracy, motion = (
        import_module(f"scripts.{module}").render_panel
        for module in ("step-4b_basic-accuracy", "step-4a_basic-head")
    )
    scores = pd.read_csv(
        generated / "evoked-response/split-half-by-sensor.tsv", sep="\t"
    )
    scores["subject"] = scores["participant"].str.removeprefix("sub-").astype(int)
    figure = plot_figure_6(
        config,
        (accuracy, motion, partial(plot_sensor_reliability, scores=scores)),
    )
    options = {"dpi": 300, "bbox_inches": figure.bbox_inches, "transparent": True}
    with plt.rc_context({"svg.fonttype": "none"}):
        figure.savefig(generated / FIGURE6_LABELED_SOURCE, **options)
        for row in figure.subfigs[:2]:
            for labels_axis in row.axes[0].child_axes:
                labels_axis.set_xlabel("")
        figure.savefig(generated / FIGURE6_SOURCE, **options)
    plt.close(figure)
