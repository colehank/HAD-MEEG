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
| [`step-4d_evoked-response.py`](step-4d_evoked-response.py) | Plot video-onset responses and compute split-half reliability from epochs. |
| [`step-5a_rsa-roiplot.py`](step-5a_rsa-roiplot.py) | Plot cortical regions of interest for the representational similarity analysis (RSA). |
| [`step-5b_rsa-corr.py`](step-5b_rsa-corr.py) | Compute cross-modal RSA from the group evoked responses in step 2b and the bundled fMRI dissimilarity matrices. |
| [`step-5c_rsa-plot.py`](step-5c_rsa-plot.py) | Plot representational dissimilarity matrices and correlation time courses using outputs from steps 2b and 5b. |

The R source for the action-category diagram is [`plot_class_circle.r`](plot_class_circle.r).

To export the manuscript figures, install `librsvg` so that `rsvg-convert` is on your `PATH`, then run the figure builder from the repository root.

```bash
uv run scripts/make_figures.py
```

Each main figure is fitted proportionally to 297 mm wide with automatic height and 0.5 mm margins. The SVG, vector PDF, transparent PNG (330 dpi) and RGB TIFF (600 dpi, lossless LZW, 7016 pixels wide) share this layout. Separate panels retain their assembled scale. The combined PDF fits each figure on one landscape A4 page, reducing tall figures only in this preview.

Set `[layout].export_margin_mm` in `resources/paper_figures/figure_style.toml` to change the final margins. The layout spacing and typography are applied before fitting. Run the full build to refresh the combined PDF after a layout change.

The full build writes figures and panels, including TIFF exports, to `results/figs/figN/` and combines the figures in `results/figs/all_figs.pdf`. Use `--figures fig2 fig5` to export selected figures.

Figure 6 uses the compact plotting tables in `resources/paper_figures/quality-data/`, so redrawing it does not require loading M/EEG recordings. Use `--quality-data-dir` to supply recomputed tables in the same format. Figure 6c shows participant SNR distributions; Figure 6d shows sensor maps for 0–2000 ms and four consecutive 500-ms windows, with a shared color scale within each modality. Their layout, colormap, fonts and export settings are controlled by `resources/paper_figures/figure_style.toml`.
