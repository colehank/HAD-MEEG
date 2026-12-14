"""Figure 5 – representative paths from the current HAD-MEEG BIDS dataset."""

from .ellipsis import draw_ellipsis, ellipsis_dimensions, ellipsis_geometry
from .svg import canvas, element, panel_letter, path, text

SUBJECT = "sub-01"
EMPTY_ROOM = "sub-emptyroom"
EMPTY_SESSION = "ses-20211110"
STIMULUS = "v_Archery_id_HK6KJpYN16E_start_81.0_label_1.mp4"
TREE = {
    "x_left": 10,
    "x_right": 314,
    "line_height": 11.1,
    # Fill the shorter overview/derivatives column without stretching its text.
    "left_line_height": 12.7,
    "line_width": 0.85,
    "line_color": "#161616",
    "depth_step": 11,
    "label_gap": 3,
    "font_size": 8.2,
    "directory_color": "#23638f",
}


def recording(modality):
    prefix = f"{SUBJECT}_ses-{modality}"
    run = f"{prefix}_task-action_run-01"
    sidecars = (
        [
            f"{prefix}_space-CapTrak_electrodes.tsv",
            f"{prefix}_space-CapTrak_coordsystem.json",
        ]
        if modality == "eeg"
        else [f"{prefix}_coordsystem.json"]
    )
    return {
        f"ses-{modality}/": {
            f"{modality}/": [
                *sidecars,
                f"{run}_channels.tsv",
                f"{run}_{modality}.{'set' if modality == 'eeg' else 'fif'}",
                f"{run}_{modality}.json",
                f"{run}_events.tsv",
                f"{run}_events.json",
                "…",
            ],
            f"{prefix}_scans.tsv": None,
        }
    }


def examples():
    prefix = f"{EMPTY_ROOM}_{EMPTY_SESSION}"
    root = [
        "dataset_description.json",
        "participants.json",
        "participants.tsv",
        "README",
        "space-CapTrak_electrodes.json",
        "sub-xx/",
        f"{EMPTY_ROOM}/",
        "derivatives/",
        "stimuli/",
    ]
    raw = {
        f"{SUBJECT}/": {
            **recording("eeg"),
            **recording("meg"),
            "ses-mri/": {
                "anat/": [
                    f"{SUBJECT}_ses-mri_T1w.nii.gz",
                    f"{SUBJECT}_ses-mri_T1w.json",
                ]
            },
        },
        f"{EMPTY_ROOM}/": {
            f"{EMPTY_SESSION}/": {
                "meg/": [
                    f"{prefix}_task-noise_channels.tsv",
                    f"{prefix}_task-noise_meg.fif",
                    f"{prefix}_task-noise_meg.json",
                ],
                f"{prefix}_scans.tsv": None,
            },
            "…": None,
        },
        "sub-xx/": None,
    }
    derivatives = {
        "derivatives/": {
            "detailed_events/": [f"{SUBJECT}_events.tsv", "…"],
            "preproc/": {
                f"{SUBJECT}/": [
                    f"{SUBJECT}_ses-eeg_task-action_run-01_preproc_eeg.fif",
                    f"{SUBJECT}_ses-meg_task-action_run-01_preproc_meg.fif",
                    "…",
                ],
                "…": None,
            },
            "epochs/": [f"{SUBJECT}_epo_meg.fif", f"{SUBJECT}_epo_eeg.fif", "…"],
        },
        "stimuli/": {"Archery/": [STIMULUS, "…"], "…": None},
    }
    return root, raw, derivatives


def draw_tree(parent, x, y, root, children, *, style, line_height=None):
    cfg = TREE
    dx = cfg["depth_step"]
    dy = cfg["line_height"] if line_height is None else line_height
    font = cfg["font_size"]
    diameter, dot_gap = ellipsis_dimensions(
        style, style["width_mm"] / 620, cfg["line_width"]
    )
    _, half_width, _ = ellipsis_geometry(0, diameter, dot_gap)
    text(parent, x, y, root, font, fill=cfg["directory_color"])

    rows, spines = [], []

    def visit(entries, depth, parent_row):
        items = (
            list(entries.items())
            if isinstance(entries, dict)
            else [(key, None) for key in entries]
        )
        child_rows = []
        for key, below in items:
            row = len(rows) + 1
            rows.append((row, depth, key))
            child_rows.append(row)
            if below:
                visit(below, depth + 1, row)
        if child_rows:
            spines.append((depth, parent_row, child_rows[-1]))

    visit(children, 0, 0)
    # Draw every directory's vertical stem once. Shared round-capped fragments
    # otherwise leave little crossbars or dark joins at successive row boundaries.
    for index, (depth, first_row, last_row) in enumerate(spines):
        px = x + depth * dx + 2
        path(
            parent,
            f"M{px},{y + first_row * dy + 2.2} V{y + last_row * dy - 2.4}",
            width=cfg["line_width"],
            stroke=cfg["line_color"],
            linecap="butt",
            id=f"{parent.get('id')}-spine-{index}",
        )
    for row, depth, key in rows:
        py = y + row * dy
        px = x + depth * dx + 2
        label_x = px + dx
        path(
            parent,
            f"M{px},{py - 2.4} h{dx - cfg['label_gap']}",
            width=cfg["line_width"],
            stroke=cfg["line_color"],
            linecap="butt",
            id=f"{parent.get('id')}-branch-{row}",
        )
        if key == "…":
            # Directory continuations start where an ordinary entry's text starts;
            # the leading gap is the label indent, not the axis-break dot spacing.
            dots = draw_ellipsis(
                parent,
                label_x + half_width - dot_gap,
                py - 2.4,
                diameter,
                dot_gap,
                key=f"{parent.get('id')}-ellipsis-{row}",
            )
            dots.set("data-line-id", f"{parent.get('id')}-branch-{row}")
            dots.set("data-line-label-gap", str(cfg["label_gap"]))
        else:
            text(
                parent,
                label_x,
                py,
                key,
                font,
                fill=cfg["directory_color"] if key.endswith("/") else "#161616",
            )

    return len(rows)


def build_bids_tree(style):
    root, raw, derivatives = examples()
    fig = canvas(620, 430, style["width_mm"], style["font"])
    left, right = TREE["x_left"], TREE["x_right"]
    for letter, key, x, y, label, children in (
        ("a", "dataset-root", left, 18, "HAD-MEEG/", root),
        ("b", "raw-recordings", right, 18, "./", raw),
        ("c", "derivatives-and-stimuli", left, 160, "./", derivatives),
    ):
        group = element(fig, "g", id=key)
        panel_letter(group, x, y, letter)
        line_height = (
            TREE["line_height"] if key == "raw-recordings" else TREE["left_line_height"]
        )
        last = draw_tree(
            group, x, y + 17, label, children, style=style, line_height=line_height
        )
        if y + 17 + last * line_height > 428:
            raise ValueError(f"Figure 5{letter} exceeds the drawing height.")
    return fig
