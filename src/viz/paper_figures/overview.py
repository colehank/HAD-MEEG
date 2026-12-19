"""Figures 1 and 2 – acquisition, trial structure, and the action taxonomy."""

import csv
from math import cos, pi, sin

from .ellipsis import draw_ellipsis, ellipsis_dimensions, ellipsis_geometry
from .svg import (
    ASSETS,
    arrow,
    canvas,
    element,
    image,
    panel,
    path,
    reserve_content_margin,
    stealth_arrow,
    text,
)


# Figure 1 positions are in a 600 × 357 drawing box.
OVERVIEW = {
    "left_recorder": 82,
    "right_recorder": 518,
    "frame_x": 6,
    "frame_y": 173,
    "frame_width": 84,
    "frame_height": 85,
    "focus_frame": 3,  # zero-based
    "fixation_xy": (0.5, 0.5),  # normalized screen center
    "frame_fit": "none",  # use "xMidYMid slice" to crop instead of stretching
    "frame_bottom_crop": 0.075,
    "focus_line_width": 1.2,
    "guide_line_width": 0.8,
    "partial_video_s": 0.8,
    "text_size": 10.6,
    "line_width": 1.2,
    "frames": [f"frame-{n:02d}.jpg" for n in range(1, 8)],
}
HAD_FMRI_COHORT = range(1, 31)
EEG_MISSING_SUBJECTS = (5, 17, 25)
EEG_NEW_SUBJECTS = (31,)

# In the published order around the ring, with node and label colors.
BRANCHES = {
    "Eating": ("#73b539", "#5c912d"),
    "Housework": ("#cfc050", "#91842f"),
    "Personal Care": ("#df978d", "#a3655e"),
    "Socializing": ("#21a5c0", "#1c8195"),
    "Sports": ("#0ba869", "#0a8054"),
}
TAXONOMY = {"center": 323, "radius": 207, "leaf_font": 7.0, "start_deg": -91}
TAXONOMY_FIGURE = {"width": 900, "height": 626, "radius": 215}


def taxonomy(parent, classes, *, center=None, radius=None):
    if center is None:
        center = (TAXONOMY["center"],) * 2
    if radius is None:
        radius = TAXONOMY["radius"]
    center_x, center_y = center
    origin = TAXONOMY["start_deg"] * pi / 180
    branches = {
        key: sorted(
            row["class_name"] for row in classes if row["superclass_level0"] == key
        )
        for key in BRANCHES
    }
    if len(classes) != 180 or sum(map(len, branches.values())) != len(classes):
        raise ValueError(
            "The taxonomy must describe 180 classes under the five HAD parents."
        )

    def point(distance, angle):
        return (
            center_x + distance * cos(angle),
            center_y + distance * sin(angle),
        )

    def coords(pair):
        return ",".join(f"{item:.5f}" for item in pair)

    links = element(parent, "g", id="taxonomy-links")
    nodes = element(parent, "g", id="taxonomy-nodes")
    labels = element(parent, "g", id="taxonomy-labels")
    step = 2 * pi / len(classes)
    offset = 0
    for branch, names in branches.items():
        color, ink = BRANCHES[branch]
        middle = origin + (offset + (len(names) - 1) / 2) * step
        base = point(radius * 0.43, middle)
        path(
            links,
            f"M{center_x:g},{center_y:g} L{coords(base)}",
            stroke="#d7ccd7",
            width=0.65,
            opacity=0.55,
        )
        element(
            nodes,
            "circle",
            cx=base[0],
            cy=base[1],
            r=6 + 0.34 * len(names),
            fill=color,
            fill_opacity=0.51,
        )
        text(
            labels,
            base[0],
            base[1] + 5,
            branch,
            17.5,
            bold=True,
            anchor="middle",
            fill=ink,
            role="taxonomy_branch",
        )
        for name in names:
            angle = origin + offset * step
            tip = point(radius, angle)
            c1 = point(radius * 0.76, middle)
            c2 = point(radius * 0.79, angle)
            path(
                links,
                f"M{coords(base)} C{coords(c1)} {coords(c2)} {coords(tip)}",
                stroke=color,
                width=0.66,
                opacity=0.48,
            )
            element(
                nodes,
                "circle",
                cx=tip[0],
                cy=tip[1],
                r=2.95,
                fill=color,
                fill_opacity=0.57,
            )
            x, y = point(radius + 6, angle)
            left = cos(angle) < 0
            rotation = angle * 180 / pi + (180 if left else 0)
            text(
                labels,
                x,
                y,
                name,
                TAXONOMY["leaf_font"],
                anchor="end" if left else "start",
                dominant_baseline="central",
                transform=f"rotate({rotation:.6f} {x:.5f} {y:.5f})",
                fill=ink,
                role="taxonomy_leaf",
            )
            offset += 1
    element(
        nodes,
        "circle",
        cx=center_x,
        cy=center_y,
        r=34,
        fill="#eccdff",
        fill_opacity=0.56,
    )
    text(
        labels,
        center_x,
        center_y + 11,
        "HAD",
        32,
        anchor="middle",
        bold=True,
        fill="#aa56d7",
        role="taxonomy_title",
    )


def load_classes(table):
    with table.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def build_taxonomy(style, table):
    width, height = (TAXONOMY_FIGURE[dim] for dim in ("width", "height"))
    fig = canvas(width, height, style["width_mm"], style["font"])
    taxonomy(
        element(fig, "g", id="taxonomy"),
        load_classes(table),
        center=(width / 2, height / 2),
        radius=TAXONOMY_FIGURE["radius"],
    )
    return fig


def build_overview(style, table):
    fig = canvas(600, 357, style["width_mm"], style["font"])
    cfg = OVERVIEW
    size, rule = cfg["text_size"], cfg["line_width"]
    reserve_content_margin(
        fig,
        style,
        cfg["frame_x"] - rule / 2,
        cfg["frame_x"] + len(cfg["frames"]) * cfg["frame_width"] + rule / 2,
    )
    left, right = cfg["left_recorder"], cfg["right_recorder"]
    cohort_size = len(HAD_FMRI_COHORT)
    returning_eeg = cohort_size - len(EEG_MISSING_SUBJECTS)

    cohort = element(fig, "g", id="cohorts")
    task = element(fig, "g", id="recordings-and-task")
    text(
        cohort,
        300,
        15,
        f"{cohort_size} participants from HAD-fMRI",
        size,
        anchor="middle",
        bold=True,
    )
    branch_y, arrow_y = 31.5, 46.5
    path(cohort, f"M300,19.5 V{branch_y}", width=rule, id="cohort-stem")
    for x, mode, participants in (
        (left, "MEG", f"All {cohort_size}"),
        (
            right,
            "EEG",
            f"{returning_eeg} returning + {len(EEG_NEW_SUBJECTS)} newly recruited",
        ),
    ):
        connector = element(cohort, "g", id=f"cohort-to-{mode.lower()}")
        stealth_arrow(
            connector,
            ((300, branch_y), (x, branch_y), (x, arrow_y)),
            width=rule,
        )
        text(
            connector, (300 + x) / 2, branch_y - 3.6, participants, 9.5, anchor="middle"
        )
        text(cohort, x, 59, f"{mode} recordings", size, anchor="middle", bold=True)
        icon = element(task, "g", id=f"{mode.lower()}-icon")
        if mode == "EEG":
            icon.set("transform", f"translate({2 * x} 0) scale(-1 1)")
        panel(
            icon,
            ASSETS / "fig1" / f"{mode.lower()}-recording.svg",
            f"{mode.lower()}-recording",
            (x - 38, 63, 76, 69),
        )
        text(
            task,
            x,
            146,
            "273 channels" if mode == "MEG" else "64 channels",
            size,
            anchor="middle",
        )
        text(
            task,
            x,
            160,
            "24 hours" if mode == "MEG" else "21 hours",
            size,
            anchor="middle",
        )

    stimuli = element(task, "g", id="stimulus-library")
    ring = element(
        stimuli,
        "g",
        id="taxonomy-inset",
        transform="translate(242 40) scale(0.18)",
        opacity=0.32,
    )
    taxonomy(ring, load_classes(table))
    for n, line in enumerate(("Human Action videos", "180 categories", "20k+ videos")):
        text(stimuli, 300, 97 + n * 13, line, size, bold=n == 0, anchor="middle")
    for key, d in {
        "toward-meg": "M214,101 H181 V95 L170,106 L181,117 V111 H214 Z",
        "toward-eeg": "M386,101 H419 V95 L430,106 L419,117 V111 H386 Z",
        "toward-frame": "M295,147 V158 H289 L300,169 L311,158 H305 V147 Z",
    }.items():
        path(stimuli, d, width=rule, fill="white", id=key)

    frames = element(task, "g", id="video-frames")
    x0, y0 = cfg["frame_x"], cfg["frame_y"]
    w, h = cfg["frame_width"], cfg["frame_height"]
    zoom = 1 / (1 - cfg["frame_bottom_crop"])
    clips = element(frames, "defs")
    for index, filename in enumerate(cfg["frames"]):
        x = x0 + index * w
        key = f"video-frame-window-{index + 1}"
        clip = element(clips, "clipPath", id=key, clipPathUnits="userSpaceOnUse")
        element(clip, "rect", x=x, y=y0, width=w, height=h)
        # Frame the supplied illustration in a fixed viewport; keep source JPEGs intact.
        image(
            frames,
            ASSETS / "fig1" / filename,
            x - (zoom - 1) * w / 2,
            y0,
            w * zoom,
            h * zoom,
            fit=cfg["frame_fit"],
            id=f"video-frame-{index + 1}",
            clip_path=f"url(#{key})",
        )
    focal_x = x0 + cfg["focus_frame"] * w
    element(
        frames,
        "rect",
        x=focal_x,
        y=y0,
        width=w,
        height=h,
        fill="none",
        stroke="#111",
        stroke_width=cfg["focus_line_width"],
    )
    fix_x, fix_y = cfg["fixation_xy"]
    element(
        frames,
        "circle",
        id="stimulus-fixation",
        cx=focal_x + w * fix_x,
        cy=y0 + h * fix_y,
        r=1.26,
        fill="#fff",
        stroke="#000",
        stroke_width=0.84,
    )
    end_x = x0 + len(cfg["frames"]) * w
    bottom = y0 + h
    path(frames, f"M{focal_x},{bottom} v12 M{focal_x + w},{bottom} v12", width=rule)
    arrow(frames, focal_x + w * 0.26, bottom + 8, focal_x + 1, bottom + 8, width=rule)
    arrow(
        frames, focal_x + w * 0.74, bottom + 8, focal_x + w - 1, bottom + 8, width=rule
    )
    text(frames, focal_x + w / 2, bottom + 12, "16°", size, anchor="middle")

    timeline = element(task, "g", id="trial-timeline")
    high, low = 296, 307
    video_s, fixation_s, fifth_fixation_s = 2, 1, 4
    length, gap = ellipsis_dimensions(
        style, style["width_mm"] / float(fig.get("viewBox").split()[2])
    )
    # The visible dash ends share the outer bounds of the run bracket.
    _, _, marks = ellipsis_geometry(0, length, gap)
    left_center = x0 - rule / 2 - marks[0][0]
    right_center = end_x + rule / 2 - marks[-1][1]
    left_limit = ellipsis_geometry(left_center, length, gap)[1]
    right_limit = ellipsis_geometry(right_center, length, gap)[0]
    # Show the end of the preceding clip and the start of the following clip.
    # The five complete clips still have 1-s fixation gaps within the group,
    # with a 4-s fixation after every fifth clip.
    partial_s = cfg["partial_video_s"]
    onsets = [
        partial_s + fifth_fixation_s + i * (video_s + fixation_s) for i in range(5)
    ]
    next_onset = onsets[-1] + video_s + fifth_fixation_s
    window_s = next_onset + partial_s
    units_per_second = (right_limit - left_limit) / window_s

    def timeline_x(seconds):
        return left_limit + seconds * units_per_second

    focus_onset = onsets[2]
    focus_start = timeline_x(focus_onset)
    focus_end = timeline_x(focus_onset + video_s)
    path(
        timeline,
        f"M{x0},{bottom + 4} L{focus_start:.5f},{high} M{end_x},{bottom + 4} L{focus_end:.5f},{high}",
        width=cfg["guide_line_width"],
        id="trial-frame-guides",
    )
    signal = f"M{left_limit:.5f},{high} H{timeline_x(partial_s):.5f} V{low}"
    for onset in onsets:
        signal += f" H{timeline_x(onset):.5f} V{high} H{timeline_x(onset + video_s):.5f} V{low}"
    path(
        timeline,
        signal + f" H{timeline_x(next_onset):.5f} V{high} H{right_limit:.5f}",
        width=rule,
        id="trial-signal",
        linecap="butt",
    )
    for side, center in (
        ("left", left_center),
        ("right", right_center),
    ):
        marks = draw_ellipsis(
            timeline,
            center,
            high,
            length,
            gap,
            width=rule,
            key=f"trial-ellipsis-{side}",
        )
        marks.set("data-line-id", "trial-signal")
    for x, y, label in (
        (timeline_x(focus_onset + video_s / 2), high - 4, "2 s"),
        (timeline_x(focus_onset + video_s + fixation_s / 2), low + 14, "1 s"),
        (timeline_x(next_onset - fifth_fixation_s / 2), low + 14, "4 s / 5 trials"),
    ):
        text(timeline, x, y, label, size, anchor="middle")
    path(timeline, f"M{x0},326 v7 H254 M346,333 H{end_x} v-7", width=rule)
    text(timeline, 300, 336.5, "90 trials / run", size, anchor="middle")
    text(timeline, 300, 350, "8 runs / session / participant", size, anchor="middle")
    return fig
