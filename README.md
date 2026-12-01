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
