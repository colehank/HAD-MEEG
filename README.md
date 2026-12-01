# HAD-MEEG: Human Action Dataset of Magnetoencephalography and Electroencephalography

This repository provides the codebase for preprocessing, validation, and visualization associated with the *[A large-scale MEG and EEG dataset for human action recognition]()*.
![Pipeline Diagram](resources/overview.png)

## Installation
Code is tested with **Python 3.11+** on Linux and MacOS.

```bash
git clone https://github.com/colehank/HAD-MEEG.git
cd HAD-MEEG
```

This project uses [`uv`]((https://docs.astral.sh/uv/getting-started/installation/)) for Python dependency management.
```bash
uv sync
```

Or, you can still install the dependencies with pip.

```bash
# using venv
python -m venv .venv
source .venv/bin/activate # On Windows: .venv\Scripts\activate

# or using conda
# conda create -n had-meeg python=3.11
# conda activate had-meeg

pip install -r requirements.txt
```

## Configuration

For data-dependent commands, download HAD-MEEG from OpenNeuro
[ds007353](https://openneuro.org/datasets/ds007353), copy `.env_example` to
`.env`, and set `MEEG_BIDS_ROOT` to the directory containing
`dataset_description.json`. `MEEG_DERIVATIVES_ROOT` defaults to
`<BIDS_ROOT>/derivatives`. Set it explicitly if the directories are separate.
`MEEG_RESULTS_ROOT` controls the output of the individual analysis scripts.

## Usage

### Generate the paper figures

Set `MEEG_BIDS_ROOT` in `.env` to the complete HAD-MEEG dataset, including the
raw recordings and the published `derivatives/preproc`, `derivatives/epochs`,
and `derivatives/detailed_events` directories. Install `rsvg-convert` with
`brew install librsvg` on macOS or `sudo apt install librsvg2-bin` on Debian and
Ubuntu. From the repository root, run

```bash
uv run scripts/make_figures.py
```

Each artifact is exported as SVG, PDF, and PNG. Figures 1–3 are single-panel
figures. Figures 4–7 also have lettered panel exports. The combined PDF contains
one landscape A4 page per figure.

`fig6` shares a participant axis across its three rows. Its individual panels
include their own participant labels.

```text
results/figs/
├── fig1/fig1.{svg,pdf,png}
├── …
├── fig6/fig6.{svg,pdf,png}
├── fig6/fig6-a.{svg,pdf,png}
├── fig6/fig6-b.{svg,pdf,png}
├── fig6/fig6-c.{svg,pdf,png}
├── fig7/…
└── all_figs.pdf
```

Use `--bids-root` to select a dataset for one run or `--output-dir` to choose
the figure directory. When using `--bids-root`, derivatives default to its
`derivatives/` subdirectory. Pass `--derivatives-root` to override that path.

Use `--figures` to build a subset. For example, the following command requires
only the repository assets and works without a dataset or `.env`:

```bash
uv run scripts/make_figures.py --figures fig1 fig2 fig3 fig5 fig7
```

Figure 4 needs raw and preprocessed MEG and EEG for `sub-01/run-01` and
`sub-02/run-02`. Figure 6 needs detailed event tables, raw MEG runs for head
movement, at least one raw EEG file per recorded EEG participant for the
modality labels, and the complete paper cohort's 250 Hz epochs. The command
lists missing input files before rendering the selected figures. A build of
all seven figures refreshes `all_figs.pdf`. Figure 7 uses the archived 200 Hz
RSA values and artwork in `resources/paper_figures/`.

### Running Analysis Scripts
Run individual scripts from the repository root:

```bash
uv run scripts/step-1_preprocessing.py
uv run scripts/step-2a_epoching.py
```

`step-1` preprocesses the selected raw recordings and opens the manual ICA
review if matching labels are unavailable. `step-2a` discovers runs from the
BIDS recordings, accepts both the published and generated preproc layouts,
and requires `detailed_events/sub-XX_events.tsv` for each participant. Obtain
those tables from the released derivatives. The raw BIDS event sidecars
contain timing and trigger codes, while the detailed tables provide the
stimulus labels and behavioral responses. Use a working derivatives directory
when regenerating epochs, since `step-2a` replaces same-named files.

With only the shared epochs, calculate split-half scores directly:

```bash
uv run scripts/step-4d_evoked-response.py --epochs-dir /path/to/epochs \
  --output-dir results/evoked-response --scores-only
```

### Working with Epochs

#### Filtering by Action Class
Trial metadata is embedded in `mne.Epochs.metadata`, allowing you to filter epochs by action class or hierarchical categories.

**Filter by specific action:**
```python
import mne

epo = mne.read_epochs("HAD-MEEG/derivatives/epochs/sub-01_epo_meg.fif")
surfing_epo = epo[epo.metadata["class_name"] == "Surfing"]
```

**Filter by hierarchical categories:**
```python
import mne

epo = mne.read_epochs("HAD-MEEG/derivatives/epochs/sub-01_epo_meg.fif")

# Level 1: Participating in Sports, Exercise, or Recreation
sports_epo = epo[epo.metadata["superclass_level1"] == "Participating in Sports, Exercise, or Recreation"]

# Level 2: Participating in water sports
water_sports_epo = sports_epo[sports_epo.metadata["superclass_level2"] == "Participating in water sports"]

# Specific class: Surfing
surfing_epo = water_sports_epo[water_sports_epo.metadata["class_name"] == "Surfing"]
```
