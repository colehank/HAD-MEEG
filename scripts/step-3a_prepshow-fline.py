"""Visualize power spectral density (PSD) comparison between raw and preprocessed MEG/EEG data.

This script generates a 2x2 grid plot comparing PSD across all channels for:
- Raw MEG data vs. preprocessed MEG data
- Raw EEG data vs. preprocessed EEG data
"""

# %%
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import mne
import numpy as np
from matplotlib import colormaps
from matplotlib import font_manager as fm
from matplotlib.gridspec import GridSpec
from mne.io import BaseRaw
from mne_bids import read_raw_bids
from loguru import logger
from src import DataConfig, PlotConfig
from src.viz.paper_figures import PSD_EXAMPLE, example_recordings

# Configuration
cfg_data = DataConfig()
cfg_plot = PlotConfig()

# Output configuration
save_dir = cfg_data.results_root / "prepshow-fline"
save_dir.mkdir(parents=True, exist_ok=True)

# Visualization constants
N_COLORS = 290  # Number of colors in colormap (should exceed number of channels)
ALPHA = 0.4  # Transparency for channel lines
LINEWIDTH = 0.1  # Line width for channel plots
FREQ_MIN = 0.1  # Minimum frequency for PSD plot (Hz)
FREQ_MAX = 110  # Maximum frequency for PSD plot (Hz)
PSD_MIN = -10  # Minimum PSD value for y-axis (dB)
PSD_MAX = 40  # Maximum PSD value for y-axis (dB)
FONTSIZE = cfg_plot.font_size
FONT_PATH = cfg_plot.font_path
fm.fontManager.addfont(FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=FONT_PATH).get_name()
# Setup font


# %%
# Utility functions
def align_raw(raw: BaseRaw, params: dict[str, float]) -> BaseRaw:
    """Align raw data to match preprocessing parameters.

    Args:
        raw: Raw MEG/EEG data object.
        params: Dictionary containing alignment parameters:
            - sfreq: Target sampling frequency (Hz)
            - hfreq: High-pass filter frequency (Hz)
            - lfreq: Low-pass filter frequency (Hz)

    Returns:
        Aligned raw data with matched sampling rate and frequency band.
    """
    raw = raw.copy().load_data()

    # Select appropriate channel type
    dtype = "meg" if "meg" in raw else "eeg" if "eeg" in raw else None
    if dtype == "meg":
        raw = raw.pick_types(meg="mag", ref_meg=False)
    elif dtype == "eeg":
        raw = raw.pick_types(eeg=True)

    # Apply resampling and filtering
    raw.resample(params["sfreq"])
    raw.filter(params["hfreq"], params["lfreq"])

    return raw


def plot_psd_all_channels(
    psd: mne.time_frequency.Spectrum,
    ax: plt.Axes,
    colors: dict,
    alpha: float = 0.15,
    linewidth: float = 0.5,
) -> None:
    """Plot PSD for all channels with whitening normalization.

    Args:
        psd: Computed power spectral density object.
        ax: Matplotlib axes to plot on.
        colors: Map from channel name to its plotting color.
        alpha: Transparency level for channel lines (0-1).
        linewidth: Width of channel lines.
    """
    psd_data = psd.get_data()
    freqs = psd.freqs

    # Convert to dB scale
    psd_data_db = 10 * np.log10(psd_data)

    # Whiten by removing channel-wise mean
    psd_data_db_mean = np.mean(psd_data_db, axis=1, keepdims=True)
    psd_data_db -= psd_data_db_mean

    # Plot each channel
    for name, channel_psd in zip(psd.ch_names, psd_data_db, strict=True):
        ax.plot(
            freqs,
            channel_psd,
            color=colors[name],
            alpha=alpha,
            linewidth=linewidth,
        )


# %%
# Main execution
if __name__ == "__main__":
    # Load raw and preprocessed data
    (meg, preproc_meg), (eeg, preproc_eeg) = example_recordings(cfg_data, PSD_EXAMPLE)
    raw_meg = read_raw_bids(meg)
    raw_eeg = read_raw_bids(eeg)
    logger.info("Loaded raw MEG and EEG data.")
    clean_meg = mne.io.read_raw(preproc_meg)
    clean_eeg = mne.io.read_raw(preproc_eeg)

    # Align raw data to match preprocessing parameters
    align_params = {
        "lfreq": clean_meg.info["lowpass"],
        "hfreq": clean_meg.info["highpass"],
        "sfreq": clean_meg.info["sfreq"],
    }
    logger.info("Aligned raw MEG and EEG data to match preprocessing parameters.")
    raw_meg = align_raw(raw_meg, align_params)
    raw_eeg = align_raw(raw_eeg, align_params)

    # Compute power spectral density
    raw_psd_meg = raw_meg.compute_psd()
    raw_psd_eeg = raw_eeg.compute_psd()
    clean_psd_meg = clean_meg.compute_psd()
    clean_psd_eeg = clean_eeg.compute_psd()

    # Give a recorded channel the same color before and after preprocessing.
    cmap = colormaps["Spectral_r"].resampled(N_COLORS)
    palette = [cmap(i / (N_COLORS - 1)) for i in range(N_COLORS)]
    meg_colors = dict(
        zip(raw_psd_meg.ch_names, palette[: len(raw_psd_meg.ch_names)], strict=True)
    )
    eeg_colors = dict(
        zip(raw_psd_eeg.ch_names, palette[: len(raw_psd_eeg.ch_names)], strict=True)
    )

    # Create custom formatter for x-axis ticks
    freq_formatter = ticker.FuncFormatter(
        lambda x, _: f"{x:.1f}" if x == 0.1 else f"{int(x)}"
    )
    logger.info("Plotting.")
    # Create figure with 2x2 grid layout
    plt.close("all")
    fig = plt.figure(figsize=(12, 3), dpi=300)

    gs = GridSpec(2, 2)
    ax3 = fig.add_subplot(gs[1:, :1])  # Bottom-left: MEG preprocessed
    ax4 = fig.add_subplot(gs[1:, 1:])  # Bottom-right: EEG preprocessed
    ax1 = fig.add_subplot(gs[:1, :1], sharex=ax3, sharey=ax3)  # Top-left: MEG raw
    ax2 = fig.add_subplot(gs[:1, 1:], sharex=ax4, sharey=ax4)  # Top-right: EEG raw

    plot_psd_all_channels(
        raw_psd_meg, ax=ax1, colors=meg_colors, alpha=ALPHA, linewidth=LINEWIDTH
    )
    plot_psd_all_channels(
        raw_psd_eeg, ax=ax2, colors=eeg_colors, alpha=ALPHA, linewidth=LINEWIDTH
    )
    plot_psd_all_channels(
        clean_psd_meg, ax=ax3, colors=meg_colors, alpha=ALPHA, linewidth=LINEWIDTH
    )
    plot_psd_all_channels(
        clean_psd_eeg, ax=ax4, colors=eeg_colors, alpha=ALPHA, linewidth=LINEWIDTH
    )

    # Configure axes appearance
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_xlim(FREQ_MIN, FREQ_MAX)
        ax.set_xticks([0.1, 20, 40, 60, 80, 100])
        ax.set_ylim(PSD_MIN, PSD_MAX)
        ax.xaxis.set_major_formatter(freq_formatter)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=FONTSIZE - 2)

        # Hide x-axis for top row
        if ax in [ax1, ax2]:
            ax.spines["bottom"].set_visible(False)
            ax.get_xaxis().set_visible(False)

        # Add x-label for bottom row
        if ax in [ax3, ax4]:
            ax.set_xlabel("Frequency (Hz)", fontsize=FONTSIZE)

        # Add y-labels
        if ax in [ax1, ax3]:
            ax.set_ylabel(r"fT$^2$/Hz (dB)", fontsize=FONTSIZE)
        if ax in [ax2, ax4]:
            ax.set_ylabel(r"$\mu$V$^2$/Hz (dB)", labelpad=0, fontsize=FONTSIZE)

    # Add panel labels
    label_font = FONTSIZE + 2
    label_params = {
        "fontsize": label_font,
        "verticalalignment": "top",
        "horizontalalignment": "right",
    }

    ax1.text(0.95, 0.95, "MEG-raw", transform=ax1.transAxes, **label_params)
    ax2.text(0.95, 0.95, "EEG-raw", transform=ax2.transAxes, **label_params)
    ax3.text(0.95, 0.95, "MEG-cleaned", transform=ax3.transAxes, **label_params)
    ax4.text(0.95, 0.95, "EEG-cleaned", transform=ax4.transAxes, **label_params)

    # Save figure
    plt.show()
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(
            save_dir / "fline.svg",
            dpi=300,
            bbox_inches="tight",
            transparent=True,
        )
    fig.savefig(
        save_dir / "fline.png",
        dpi=300,
        bbox_inches="tight",
        transparent=True,
    )

# %%
