# %%
import numpy as np
from scipy.spatial.distance import cdist


# Negative Pearson correlation is the dissimilarity used by the paper.
RDM_LIMITS = (-1, 1)
RDM_TIMES_MS = (250, 500, 750)


def example_indices(times):
    """Find the closest recorded samples to the figure times (input in seconds)."""
    times = np.asarray(times, dtype=float) * 1000
    if times.ndim != 1 or times.size < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("Expected a strictly increasing vector of sample times.")
    if times[0] > min(RDM_TIMES_MS) or times[-1] < max(RDM_TIMES_MS):
        raise ValueError("The recording does not span the example RDM times.")
    return np.abs(times[:, None] - RDM_TIMES_MS).argmin(axis=0)


class TimeRDM:
    def __init__(self, data: np.ndarray | list[np.ndarray]) -> None:
        """Initialize the TimeRDM class with MNE Epochs.

        Parameters
        ----------
        data : np.ndarray
            The data array, shaped (n_conditions, n_features, n_times).
        """
        self.data = data

    @staticmethod
    def compute(
        data: np.ndarray,
        fill_diagonal: float = np.nan,
        metric: str = "pearson",
        normalize: bool = True,
    ) -> np.ndarray:
        """Compute Representational Dissimilarity Matrices (RDMs) for each condition.

        Parameters
        ----------
        data : np.ndarray
            Data array of shape (n_conditions, n_features, n_times).
        fill_diagonal : float | np.nan, optional
            Value to fill the diagonal of the RDMs, by default np.nan.
        metric : str, optional
            "pearson" returns −r (the default for fusion and display).
            Other metrics are passed to SciPy cdist, including "correlation"
            for the conventional 1 − r distance.

        Returns
        -------
        np.ndarray
            One square RDM per time point, with the requested diagonal fill.
        """

        # Compute RDM for each time point
        rdms = []
        n_times = data.shape[2]
        for t_idx in range(n_times):
            data_matrix = data[:, :, t_idx]  # n_conditions x n_features
            if normalize:
                data_matrix = TimeRDM._zscore_data(data_matrix)
            # Compute RDM using specified metric
            if metric == "pearson":
                rdm = -np.corrcoef(data_matrix)
            else:
                rdm = cdist(data_matrix, data_matrix, metric=metric)
            np.fill_diagonal(rdm, fill_diagonal)
            rdms.append(rdm)
        return np.array(rdms)  # n_times x n_conditions x n_conditions

    @staticmethod
    def _zscore_data(data: np.ndarray) -> np.ndarray:
        """Z-score the data across the first axis.

        Parameters
        ----------
        data : np.ndarray
            Data array of shape (n_conditions, n_features).

        Returns
        -------
        np.ndarray
            Z-scored data.
        """
        mean = np.mean(data, axis=0, keepdims=True)
        std = np.std(data, axis=0, ddof=1, keepdims=True)
        zscored = (data - mean) / std
        return zscored


# %%
