# Running Scripts

From the repository root, use `uv run scripts/step-*.py` with the script for your task.

| Script | What it does |
| --- | --- |
| [`step-1_preprocessing.py`](step-1_preprocessing.py) | Preprocess raw BIDS recordings and review ICA components. |
| [`step-2a_epoching.py`](step-2a_epoching.py) | Create video-onset epochs from preprocessed recordings and detailed events. |
| [`step-2b_make_evokeds.py`](step-2b_make_evokeds.py) | Compute participant-level and group-level evoked responses by action category from epochs. |
| [`step-3a_prepshow-fline.py`](step-3a_prepshow-fline.py) | Compare power spectra before and after preprocessing. |
| [`step-3b_prepshow-ica.py`](step-3b_prepshow-ica.py) | Plot ICA component maps and example recordings before and after artifact removal. |
| [`step-4a_basic-head.py`](step-4a_basic-head.py) | Measure and plot MEG head displacement between successive runs. |
| [`step-4b_basic-accuracy.py`](step-4b_basic-accuracy.py) | Summarize and plot behavioral accuracy from the detailed events. |
| [`step-4d_evoked-response.py`](step-4d_evoked-response.py) | Compute the Figure 6–7 tables with `--quality-data`, or explore evoked responses and split-half reliability. |
| [`step-5a_rsa-roiplot.py`](step-5a_rsa-roiplot.py) | Plot cortical regions of interest for the representational similarity analysis (RSA). |
| [`step-5b_rsa-corr.py`](step-5b_rsa-corr.py) | Compute cross-modal Spearman correlations from group evoked responses (step 2b) and the bundled fMRI dissimilarity matrices. |
| [`step-5c_rsa-plot.py`](step-5c_rsa-plot.py) | Plot full-sensor dissimilarity matrices and fusion time courses using the Figure 8 outputs of step 5b. |

The R source for the action-category diagram is [`plot_class_circle.r`](plot_class_circle.r).

To export the manuscript figures, set `MEEG_BIDS_ROOT` in `.env` and install `librsvg` so that `rsvg-convert` is on your `PATH`, then run the figure builder from the repository root.

```bash
uv run --frozen scripts/make_figures.py
```

By default, Figures 6–8 use bundled analysis tables. To recompute them from the released data and export all eight figures, run the following command.

```bash
uv run --frozen scripts/make_figures.py --recompute
```

Figure 4 requires raw and preprocessed example recordings in both modes. Recomputing Figures 6 and 7 uses raw MEG headers, detailed events and shared epochs. Recomputing Figure 8 alone only requires the shared epochs and the bundled fMRI matrices. Use `--figures fig8 --recompute` for that case.

Each main figure is fitted proportionally to 297 mm wide with automatic height and 0.5 mm margins. The SVG, vector PDF, transparent PNG (330 dpi) and RGB TIFF (600 dpi, lossless LZW, 7016 pixels wide) share this layout. Separate panels retain their assembled scale. The combined PDF fits each figure on one landscape A4 page, reducing tall figures only in this preview.

Set `[layout].export_margin_mm` in `resources/paper_figures/figure_style.toml` to change the final margins. The layout spacing and typography are applied before fitting. Run the full build to refresh the combined PDF after a layout change.

The full build writes eight figures and their panels, including TIFF exports, to `results/figs/figN/` and combines the figures in `results/figs/all_figs.pdf`. Use `--figures fig2 fig5` to export selected figures.

Figure 4 uses sub-01, run-01 from each recording session. Panel b shows 275–290 s and reads the released MEG ICA model, component labels, and bad-channel table alongside the preprocessed FIF. The display labels are cardio (IC17), blink (IC15), and saccade (IC00), using zero-based indices. The two ocular labels reflect a visual interpretation of this example. The released ICA annotations are `eye movement` for IC15 and `eye blink` for IC00.

Figure 6 shows recognition accuracy and MEG head motion. Figure 7 shows the participant SNR distributions and sensor maps for 0–2000 ms and four consecutive 500-ms windows. Both figures read the compact tables from `resources/paper_figures/quality-data/` and share the `[quality]` settings in `figure_style.toml`. Use `--quality-data-dir` to supply recomputed tables with a matching manifest.

Figure 8a uses separate left and right S1200 midthickness surfaces with the Early and Lateral masks in `resources/rois/`. The upper row shows oblique lateral views and the lower row shows oblique medial views. All four projections share one scale. The figure builder uses the bundled images in `resources/paper_figures/assets/fig8/`. To regenerate them from the meshes and masks, run `uv run --frozen scripts/render_fig8_rois.py` with a C++17 compiler available as `c++` or via `CXX`, then rebuild Figure 8.

Figure 8 uses the native 250 Hz samples. MEG runs are already aligned to each participant’s first run in step 2a. Step 2b pools trials of the same category by channel name without mapping between participants. Step 5b computes group RDMs as negative Pearson correlations (−r), followed by Spearman correlations with the fMRI RDMs. The pointwise 95% intervals use 1,000 paired bootstrap draws of category pairs with seed 20261125. The labels 250, 500 and 750 ms refer to the nearest samples at 248, 500 and 748 ms, with ties resolved toward the earlier sample.

To keep intermediate tables for inspection, run the steps below with `MEEG_RESULTS_ROOT=results`. The figure builder reads both the matrices and time courses from the same directory.

```bash
uv run --frozen scripts/step-4d_evoked-response.py --quality-data
uv run --frozen scripts/step-2b_make_evokeds.py --group-only
uv run --frozen scripts/step-5b_rsa-corr.py --figure-8
uv run --frozen scripts/make_figures.py --quality-data-dir results/quality-data --rsa-data-dir results/rsa/figure8
```
