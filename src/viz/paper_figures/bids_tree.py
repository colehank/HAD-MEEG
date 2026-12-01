"""Figure 5 – representative paths from the current HAD-MEEG BIDS dataset."""

from .svg import canvas, element, panel_letter, path, text

SUBJECT = "sub-01"
EMPTY_ROOM = "sub-emptyroom"
EMPTY_SESSION = "ses-20211110"
STIMULUS = "v_Archery_id_HK6KJpYN16E_start_81.0_label_1.mp4"
TREE = {
    "x_left": 10,
    "x_right": 314,
    "line_height": 11.1,
    "depth_step": 11,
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


def draw_tree(parent, x, y, root, children):
    cfg = TREE
    dx, dy = cfg["depth_step"], cfg["line_height"]
    font = cfg["font_size"]
    text(parent, x, y, root, font, fill=cfg["directory_color"])

    def visit(entries, depth, row, parents):
        items = (
            list(entries.items())
            if isinstance(entries, dict)
            else [(key, None) for key in entries]
        )
        for index, (key, below) in enumerate(items):
            row += 1
            py = y + row * dy
            final = index == len(items) - 1
            px = x + depth * dx + 2
            for column in parents:
                bx = x + column * dx + 2
                path(
                    parent, f"M{bx},{py - dy + 2.2} v{dy}", width=0.65, stroke="#5e6470"
                )
            path(
                parent,
                f"M{px},{py - dy + 2.2} V{py - 2.4} h{dx - 3}"
                + ("" if final else f" m{3 - dx},0 v4.6"),
                width=0.65,
                stroke="#5e6470",
            )
            text(
                parent,
                px + dx,
                py,
                key,
                font,
                fill=cfg["directory_color"] if key.endswith("/") else "#161616",
            )
            if below:
                row = visit(
                    below, depth + 1, row, parents if final else (*parents, depth)
                )
        return row

    return visit(children, 0, 0, ())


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
        last = draw_tree(group, x, y + 17, label, children)
        if y + 17 + last * TREE["line_height"] > 428:
            raise ValueError(f"Figure 5{letter} exceeds the drawing height.")
    return fig
