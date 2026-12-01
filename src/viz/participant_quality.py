"""Layout and participant-level plots for Figure 6."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.textpath import TextToPath
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from matplotlib.transforms import ScaledTranslation


PANEL_SIZE = (297 / 25.4, 3.25)  # landscape A4 width and panel height, in inches
PLOT_BOTTOM, PLOT_TOP = 0.24, 0.85
# Center all three y labels on the same vertical line.
YLABEL_X = 0.0197481
SUBJECTS = range(1, 32)
POINT_STYLE = dict(s=10, alpha=0.6, color="lightgray", edgecolor="dimgray", zorder=2)


def draw_high_electrodes(ax, rows, x, y):
    # Equal readings for the same participant get separate markers and outward labels.
    subject = rows.subject.iloc[0]
    label_y = -16  # Common electrode-label row, in points below the markers.
    for value in np.unique(y):
        same = np.flatnonzero(y == value)
        if len(same) > 1:
            x[same] = subject + np.linspace(-0.1, 0.1, len(same))
        for i in same:
            offset_x = 0
            if len(same) > 1:
                offset_x = -12 if i == same[0] else 12
            ax.annotate(
                rows.channel.iloc[i],
                (x[i], value),
                xytext=(offset_x, label_y),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=11,
                color="black",
                arrowprops=dict(
                    arrowstyle="-",
                    color="black",
                    lw=0.8,
                    # The point end is measured from the marker center.
                    shrinkA=2,
                    shrinkB=6,
                    relpos=(0.5, 1),
                ),
            )
        ax.annotate(
            f"(sub-{subject:02d})",
            (x[same].mean(), value),
            xytext=(0, label_y - 14),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=11,
            color="black",
        )
    ax.scatter(x, y, **POINT_STYLE)


def make_panel_axes(*, panel=None, sharex=None, broken=False, figsize=PANEL_SIZE):
    """Use identical plotting bounds on a standalone figure or one row of Figure 6."""
    if panel is None:
        panel = plt.figure(figsize=figsize, dpi=300, layout="none")
    panel.subplots_adjust(left=0.078, right=0.991, bottom=PLOT_BOTTOM, top=PLOT_TOP)
    high = None
    if broken:
        grid = panel.add_gridspec(2, 1, height_ratios=[1, 6], hspace=0.16)
        high = panel.add_subplot(grid[0], sharex=sharex)
        low = panel.add_subplot(grid[1], sharex=high)
    else:
        low = panel.add_subplot(111, sharex=sharex)
    return panel, high, low


def set_quality_ylabel(ax, text):
    ax.set_ylabel(text, fontsize=20, va="center")
    ax.yaxis.set_label_coords(
        YLABEL_X, (PLOT_BOTTOM + PLOT_TOP) / 2, transform=ax.get_figure().transSubfigure
    )


def single_modality_labels(meg_subjects, eeg_subjects):
    """Map participants with one recorded modality to their acquisition letter."""
    return dict.fromkeys(meg_subjects - eeg_subjects, "M") | dict.fromkeys(
        eeg_subjects - meg_subjects, "E"
    )


def _add_modality_letter(ax, label, letter, measure):
    font = label.get_fontproperties().copy()
    text = label.get_text()
    label_width = measure(text, font, "$" in text)[0]
    font.set_size(8)
    letter_width = measure(letter, font, False)[0]
    gap = 0.1  # points of additional spacing before the letter
    # Bias the group slightly right to leave more room after the preceding number.
    shift = (gap + letter_width) / 2 - 0.5
    transform = label.get_transform()
    label.set_transform(
        transform
        + ScaledTranslation(-shift / 72, 0, ax.get_figure(root=True).dpi_scale_trans)
    )
    ax.annotate(
        letter,
        xy=label.get_position(),
        xycoords=transform,
        xytext=(label_width / 2 - shift + gap, 1.5),
        textcoords="offset points",
        ha="left",
        va="top",
        fontproperties=font,
        color=label.get_color(),
        annotation_clip=False,
    )


def set_subject_ticks(ax, *, modality_labels=None, daggers=(), show_xlabel=True):
    """Show acquisition letters and panel-specific missing measurements."""
    labels = [
        rf"{subject}$^{{\mathdefault{{†}}}}$" if subject in daggers else str(subject)
        for subject in SUBJECTS
    ]
    ax.set_xticks(SUBJECTS)
    ax.set_xlim(0, 32)
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelbottom=False)
    # The primary axes share numeric coordinates. Each row has its own missing-data marks.
    labels_axis = ax.secondary_xaxis("bottom")
    labels_axis.spines[:].set_visible(False)
    labels_axis.set_xticks(SUBJECTS, labels=labels)
    labels_axis.tick_params(axis="x", length=0, pad=7, labelsize=18)
    if modality_labels:
        measure = TextToPath().get_text_width_height_descent
        for subject, label in zip(SUBJECTS, labels_axis.get_xticklabels(), strict=True):
            letter = modality_labels.get(subject)
            if letter:
                _add_modality_letter(ax, label, letter, measure)
    if show_xlabel:
        labels_axis.set_xlabel("Participants", fontsize=20)


def plot_participant_violins(ax, data, *, x, y, palette, legend="auto"):
    """Draw paired modality distributions and a pooled box for each participant."""
    sns.violinplot(
        data=data,
        x=x,
        y=y,
        hue="modality",
        hue_order=["MEG", "EEG"],
        inner=None,
        ax=ax,
        native_scale=True,
        linewidth=0,
        density_norm="width",
        split=True,
        palette=palette,
        cut=0,
        legend=legend,
    )
    sns.boxplot(
        data=data,
        x=x,
        y=y,
        showcaps=True,
        boxprops={
            "facecolor": "dimgray",
            "edgecolor": "dimgray",
            "alpha": 0.6,
            "linewidth": 0.8,
        },
        showfliers=False,
        whiskerprops={"linewidth": 1.0, "color": "dimgray"},
        medianprops={"color": "lightgoldenrodyellow", "linewidth": 2.2},
        width=0.15,
        ax=ax,
        native_scale=True,
    )


def add_modality_legend(ax):
    """Give the split violins the same MEG and EEG legend."""
    ax.legend(
        ncols=2,
        loc="lower right",
        frameon=False,
        fontsize=14,
        bbox_to_anchor=(1.01, -0.07),
        handlelength=1.6,
        columnspacing=0.4,
        handletextpad=0.3,
    )


def plot_participant_reliability(scores, palette, *, panel=None, sharex=None):
    """Plot whole-head split-half correlations on the Figure 6 participant axis."""
    paired = scores.pivot(index="subject", columns="modality", values="pearson_r")
    values = scores["pearson_r"].to_numpy()
    if not (np.isfinite(values) & (np.abs(values) <= 1)).all():
        raise ValueError("Expected finite Pearson correlations between -1 and 1.")

    fig, _, ax = make_panel_axes(panel=panel, sharex=sharex)
    offsets = {"MEG": -0.18, "EEG": 0.18}
    subjects = paired.dropna(subset=list(offsets))
    segments = [
        [(subject + offsets["MEG"], meg), (subject + offsets["EEG"], eeg)]
        for subject, meg, eeg in subjects[["MEG", "EEG"]].itertuples()
    ]
    ax.add_collection(LineCollection(segments, colors="0.73", linewidths=0.8, zorder=1))
    for modality, offset in offsets.items():
        available = paired[modality].dropna()
        ax.scatter(
            available.index + offset,
            available,
            s=25,
            color=sns.desaturate(palette[modality], 0.75),
            edgecolors="white",
            linewidths=0.4,
            zorder=2,
        )

    lower = max(-1, np.floor((values.min() - 0.03) * 10) / 10)
    ax.set_ylim(min(0.6, lower), 1.0)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=18)
    set_quality_ylabel(ax, "Split-half Pearson r")
    modality_labels = single_modality_labels(
        set(paired["MEG"].dropna().index), set(paired["EEG"].dropna().index)
    )
    set_subject_ticks(ax, modality_labels=modality_labels)
    return fig


def plot_participant_reliability_histograms(
    scores, palette, *, panel=None, sharex=None
):
    """Mirror time-resolved spatial split-half r distributions by participant."""
    edges = np.linspace(-1, 1, 81)  # 0.025 r per bin resolves the peak near 1.
    values = scores["pearson_r"].to_numpy()
    if not (np.isfinite(values) & (np.abs(values) <= 1)).all():
        raise ValueError("Expected finite Pearson correlations between -1 and 1.")

    histograms = {}
    for key, group in scores.groupby(["subject", "modality"]):
        counts, _ = np.histogram(group["pearson_r"], bins=edges)
        histograms[key] = counts / counts.sum()
    # The same horizontal scale applies to every participant and modality.
    scale = 0.44 / max(fractions.max() for fractions in histograms.values())
    fig, _, ax = make_panel_axes(panel=panel, sharex=sharex)
    colors = {
        modality: sns.desaturate(color, 0.75) for modality, color in palette.items()
    }
    directions = {"MEG": -1, "EEG": 1}
    for (subject, modality), fractions in histograms.items():
        occupied = fractions > 0
        ax.barh(
            edges[:-1][occupied],
            width=directions[modality] * scale * fractions[occupied],
            height=np.diff(edges)[occupied],
            left=subject,
            align="edge",
            color=colors[modality],
            linewidth=0,
        )

    lowest_bin = min(np.flatnonzero(fractions)[0] for fractions in histograms.values())
    ax.set_ylim(min(-0.5, edges[lowest_bin]), 1)
    ax.axhline(0, color="0.7", linewidth=0.7, linestyle="--", zorder=0)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=18)
    set_quality_ylabel(ax, "Split-half Pearson r")
    meg = set(scores.loc[scores["modality"] == "MEG", "subject"])
    eeg = set(scores.loc[scores["modality"] == "EEG", "subject"])
    set_subject_ticks(ax, modality_labels=single_modality_labels(meg, eeg))
    return fig


def plot_subject_medians(
    data,
    column,
    *,
    ylabel,
    color,
    lower_ticks,
    point_label=None,
    scatter_data=None,
    upper_limits=None,
    upper_tick=None,
    unavailable_measurements=(),
    modality_labels=None,
    figsize=PANEL_SIZE,
    panel=None,
    sharex=None,
    show_xlabel=True,
):
    """Use the full table for bars. scatter_data can explicitly omit a display-only point."""
    fig, high, low = make_panel_axes(
        panel=panel, sharex=sharex, broken=upper_limits is not None, figsize=figsize
    )
    if high is not None:
        high.spines["bottom"].set_visible(False)
        high.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        high.set_yticks([upper_tick])
        high.set_ylim(*upper_limits)
        for axis, edge in [(low, 1), (high, 0)]:
            axis.plot(
                [0],
                [edge],
                transform=axis.transAxes,
                marker=[(-1, -0.5), (1, 0.5)],
                markersize=7,
                markeredgewidth=0.9,
                color="black",
                linestyle="none",
                clip_on=False,
            )
    if (data.groupby("subject")[column].median() > lower_ticks[-1]).any():
        raise ValueError(f"A participant median for {column} exceeds the bar axis")
    sns.barplot(
        data=data,
        x="subject",
        y=column,
        native_scale=True,
        estimator=np.median,
        errorbar=None,
        width=0.6,
        color=color,
        alpha=1,
        ax=low,
        zorder=1,
    )

    displayed = data if scatter_data is None else scatter_data
    rng = np.random.default_rng(0)
    for subject, rows in displayed.groupby("subject"):
        y = rows[column].to_numpy()
        x = subject + rng.uniform(-0.1, 0.1, size=len(y))
        lower = (0 <= y) & (y <= lower_ticks[-1])
        if lower.any():
            low.scatter(x[lower], y[lower], **POINT_STYLE)
        if (~lower).any():
            upper_y = y[~lower]
            if (
                high is None
                or not (
                    (upper_limits[0] <= upper_y) & (upper_y <= upper_limits[1])
                ).all()
            ):
                raise ValueError(
                    f"sub-{subject:02d} has {column} outside the displayed range: {upper_y}"
                )
            draw_high_electrodes(high, rows.loc[~lower], x[~lower], upper_y)

    for axis in fig.axes:
        axis.spines[["right", "top"]].set_visible(False)
        axis.tick_params(axis="both", labelsize=18)
    low.set_yticks(lower_ticks)
    low.set_ylim(0, lower_ticks[-1])
    set_subject_ticks(
        low,
        modality_labels=modality_labels,
        daggers=unavailable_measurements,
        show_xlabel=show_xlabel,
    )
    set_quality_ylabel(low, ylabel)
    if point_label is not None:
        point = (
            low.collections[0]
            if low.collections
            else low.scatter([], [], **POINT_STYLE)
        )
        legend_axis = low if high is None else high
        legend_axis.legend(
            [point],
            [point_label],
            loc="upper left",
            frameon=False,
            bbox_to_anchor=(0.008, 0.99),
            fontsize=13,
            borderpad=0.08,
            borderaxespad=0,
            handlelength=1,
            handletextpad=0.35,
            scatteryoffsets=[0.54],  # Center the marker on the visible text body.
            markerscale=2,
        )

    return fig


def save_quality_panel(fig, stem: Path):
    """Use the full canvas so every export keeps the same physical scale."""
    for suffix in (".png", ".svg"):
        fig.savefig(
            stem.with_suffix(suffix),
            dpi=300,
            bbox_inches=fig.bbox_inches,
            transparent=True,
        )
