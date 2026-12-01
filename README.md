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

### Running Scripts

From the repository root, use `uv run scripts/step-*.py` with the script for your task.

| Script | What it does |
| --- | --- |
| [`step-1_preprocessing.py`](scripts/step-1_preprocessing.py) | Preprocess raw BIDS recordings and review ICA components. |
| [`step-2a_epoching.py`](scripts/step-2a_epoching.py) | Create video-onset epochs from preprocessed recordings and detailed events. |
| [`step-2b_make_evokeds.py`](scripts/step-2b_make_evokeds.py) | Compute participant-level and group-level evoked responses by action category from epochs. |
| [`step-3a_prepshow-fline.py`](scripts/step-3a_prepshow-fline.py) | Compare power spectra before and after preprocessing. |
| [`step-3b_prepshow-ica.py`](scripts/step-3b_prepshow-ica.py) | Plot ICA component maps and example recordings before and after artifact removal. |
| [`step-4a_basic-head.py`](scripts/step-4a_basic-head.py) | Measure and plot MEG head displacement between successive runs. |
| [`step-4b_basic-accuracy.py`](scripts/step-4b_basic-accuracy.py) | Summarize and plot behavioral accuracy from the detailed events. |
| [`step-4d_evoked-response.py`](scripts/step-4d_evoked-response.py) | Plot video-onset responses and compute split-half reliability from epochs. |
| [`step-5a_rsa-roiplot.py`](scripts/step-5a_rsa-roiplot.py) | Plot cortical regions of interest for the representational similarity analysis (RSA). |
| [`step-5b_rsa-corr.py`](scripts/step-5b_rsa-corr.py) | Compute cross-modal RSA from the group evoked responses in step 2b and the bundled fMRI dissimilarity matrices. |
| [`step-5c_rsa-plot.py`](scripts/step-5c_rsa-plot.py) | Plot representational dissimilarity matrices and correlation time courses using outputs from steps 2b and 5b. |

The R source for the action-category diagram is [`plot_class_circle.r`](scripts/plot_class_circle.r).

To export the manuscript figures, install `librsvg` so that `rsvg-convert` is on your `PATH`, then run the figure builder.

```bash
uv run scripts/make_figures.py
```

The full build writes figures and panels, including TIFF exports, to `results/figs/figN/` and combines the figures in `results/figs/all_figs.pdf`. Use `--figures fig2 fig5` to export selected figures.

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
