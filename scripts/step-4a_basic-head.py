# %%
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from mne.io import read_info
from mne.io.constants import FIFF
from mne.transforms import apply_trans, invert_transform
from mne_bids import BIDSPath, read_raw_bids
from src import DataConfig, PlotConfig
from src.viz.participant_quality import (
    PANEL_SIZE,
    plot_subject_medians,
    save_quality_panel,
    single_modality_labels,
)

cfg_plot = PlotConfig()

FONT_PATH = cfg_plot.font_path
ELECTRODES = ["nas", "lpa", "rpa"]
# CTF fiducial names -> FIFF cardinal identifiers (read from each run's .fif header)
_CARDINAL_IDENT = {
    "nas": FIFF.FIFFV_POINT_NASION,
    "lpa": FIFF.FIFFV_POINT_LPA,
    "rpa": FIFF.FIFFV_POINT_RPA,
}
COLORMAP = "Spectral"
cmap = plt.get_cmap(COLORMAP, 10)
colors = [cmap(i / (10 - 1)) for i in range(10)]
COLOR_MEG = colors[2]
COLOR_EEG = colors[-3]
fm.fontManager.addfont(FONT_PATH)
plt.rcParams["font.family"] = fm.FontProperties(fname=FONT_PATH).get_name()


# %%
class SensorDataLoader:
    """
    Load head-coil fiducial positions (nas/lpa/rpa) for each MEG run.

    Positions are read from every run's ``.fif`` header: the cardinal
    fiducials in ``info['dig']`` (head coordinates) are transformed into the
    device frame via ``info['dev_head_t']``, yielding one coordinate set per
    run -- the same quantity CTF's ``ds.dewar`` provided, but recovered from
    the publicly shared ``.fif`` data (no raw CTF ``.ds`` required). Head
    movement is frame-invariant, so run-to-run motion matches the CTF result
    exactly; only the absolute coordinates live in a different (rigidly
    related) reference frame.

    Parameters
    ----------
    bids_list : List[BIDSPath]
        MEG BIDSPaths, one per run.
    electrodes : List[str]
        Fiducial names to extract (subset of nas/lpa/rpa).

    Attributes
    ----------
    bids_list : List[BIDSPath]
        MEG BIDSPaths to read.
    electrodes : List[str]
        List of fiducial names.
    columns : List[str]
        Column names for the sensor data DataFrame.
    data : pd.DataFrame
        DataFrame to store the sensor positions.
    """

    def __init__(
        self,
        bids_list: List[BIDSPath],
        electrodes: List[str],
    ) -> None:
        self.bids_list = bids_list
        self.electrodes = electrodes
        self.columns = ["subjects", "session", "run"] + [
            f"{elec}_{axis}" for elec in electrodes for axis in ["x", "y", "z"]
        ]
        self.data = pd.DataFrame(columns=self.columns)

    def load_sensor_positions(self) -> pd.DataFrame:
        """
        Load fiducial positions for every MEG run.

        Returns
        -------
        pd.DataFrame
            DataFrame containing fiducial positions for all runs, sorted by
            subject, session, and run.
        """
        all_rows: List[Dict[str, Any]] = []
        for bids in self.bids_list:
            row = self._load_single_run(bids)
            if row:
                all_rows.append(row)
        self.data = (
            pd.DataFrame(all_rows, columns=self.columns)
            .sort_values(["subjects", "session", "run"])
            .reset_index(drop=True)
        )
        return self.data

    def _load_single_run(self, bids: BIDSPath) -> Optional[Dict[str, Any]]:
        """
        Read one run's fiducials from its ``.fif`` header (device frame, cm).

        Parameters
        ----------
        bids : BIDSPath
            BIDSPath of the MEG run.

        Returns
        -------
        Optional[Dict[str, Any]]
            Dictionary of fiducial positions for the run, or None if the file
            is missing or lacks the cardinal fiducials.
        """
        if not bids.fpath.exists():
            print(f"File not found: {bids.fpath}")
            return None

        if bids.extension == ".fif":
            info = read_info(bids.fpath, verbose="ERROR")
        else:
            with read_raw_bids(bids, verbose="ERROR") as raw:
                info = raw.info
        if info["dev_head_t"] is None:
            print(f"Missing device-to-head transform in {bids.fpath}")
            return None
        cardinals = {
            d["ident"]: d["r"]
            for d in info["dig"] or []
            if d["kind"] == FIFF.FIFFV_POINT_CARDINAL
        }
        head_to_dev = invert_transform(info["dev_head_t"])

        row: Dict[str, Any] = {
            "subjects": int(bids.subject),
            "session": f"ses-{bids.session}",
            "run": int(bids.run),
        }
        for elec in self.electrodes:
            ident = _CARDINAL_IDENT[elec]
            if ident not in cardinals:
                print(f"Missing {elec} fiducial in {bids.fpath}")
                return None
            # head coords (m) -> device/dewar frame -> cm (CTF ds.dewar units)
            x, y, z = apply_trans(head_to_dev, cardinals[ident]) * 100.0
            row[f"{elec}_x"], row[f"{elec}_y"], row[f"{elec}_z"] = x, y, z
        return row


class HeadMovementAnalyzer:
    """
    Class to compute and analyze head movement data.

    Parameters
    ----------
    sensor_data : pd.DataFrame
        DataFrame containing sensor positions.
    electrodes : List[str]
        List of electrode names.
    n_participants : int
        Number of participants.
    results_dir : str
        Directory where results will be saved.
    colors : List[Any]
        List of colors for plotting.
    fontsize : int
        Font size to use in plots.

    Attributes
    ----------
    sensor_data : pd.DataFrame
        DataFrame containing sensor positions.
    head_motion : pd.DataFrame
        DataFrame to store computed head motion data.
    electrodes : List[str]
        List of electrode names.
    n_participants : int
        Number of participants.
    results_dir : str
        Directory where results will be saved.
    colors : List[Any]
        List of colors for plotting.
    fontsize : int
        Font size to use in plots.
    """

    def __init__(
        self,
        sensor_data: pd.DataFrame,
        electrodes: List[str],
        n_participants: int,
        results_dir: str,
        colors: List[Any],
        fontsize: int,
    ) -> None:
        self.sensor_data = sensor_data
        self.head_motion = pd.DataFrame()
        self.electrodes = electrodes
        self.n_participants = n_participants
        self.results_dir = results_dir
        self.colors = colors
        self.fontsize = fontsize

    @staticmethod
    def calculate_distance(coord1: np.ndarray, coord2: np.ndarray) -> float:
        """
        Calculate Euclidean distance between two 3D coordinates.

        Parameters
        ----------
        coord1 : np.ndarray
            First coordinate (3D vector).
        coord2 : np.ndarray
            Second coordinate (3D vector).

        Returns
        -------
        float
            Euclidean distance between the two coordinates.
        """
        return np.linalg.norm(coord1 - coord2)

    def compute_head_movement(self) -> pd.DataFrame:
        """
        Compute head movement within and between sessions for all participants.

        Returns
        -------
        pd.DataFrame
            DataFrame containing head movement data.
        """
        participants = self.sensor_data["subjects"].unique()
        motion_records: List[Dict[str, Any]] = []

        for subjects in participants:
            participant_data = self.sensor_data[
                self.sensor_data["subjects"] == subjects
            ]
            sessions = participant_data["session"].unique()

            # Within-session head movement
            motion_records.extend(
                self._compute_within_session_movement(participant_data, subjects)
            )

            # Between-session head movement
            motion_records.extend(
                self._compute_between_session_movement(
                    participant_data, subjects, sessions
                )
            )

        self.head_motion = pd.DataFrame(motion_records)
        if self.head_motion.empty:
            self.head_motion = pd.DataFrame(
                columns=["subjects", "session", "from_run", "run", "motion", "type"]
            )
        return self.head_motion

    def _compute_within_session_movement(
        self, participant_data: pd.DataFrame, subjects: int
    ) -> List[Dict[str, Any]]:
        """
        Compute within-session head movement for a subjects.

        Parameters
        ----------
        participant_data : pd.DataFrame
            Sensor data for the subjects.
        subjects : int
            subjects number.

        Returns
        -------
        List[Dict[str, Any]]
            List of dictionaries containing within-session motion records.
        """
        motion_records: List[Dict[str, Any]] = []
        sessions = participant_data["session"].unique()
        for session in sessions:
            session_data = participant_data[
                participant_data["session"] == session
            ].sort_values("run")
            runs = session_data["run"].values
            coords = self._extract_coordinates(session_data)

            for i in range(len(runs) - 1):
                if runs[i + 1] != runs[i] + 1:
                    continue
                avg_motion = self._compute_average_motion(coords, i, i + 1)
                motion_records.append(
                    {
                        "subjects": subjects,
                        "session": session,
                        "from_run": runs[i],
                        "run": runs[i + 1],
                        "motion": avg_motion,
                        "type": "within-session",
                    }
                )
        return motion_records

    def _compute_between_session_movement(
        self, participant_data: pd.DataFrame, subjects: int, sessions: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Compute between-session head movement for a subjects.

        Parameters
        ----------
        participant_data : pd.DataFrame
            Sensor data for the subjects.
        subjects : int
            subjects number.
        sessions : np.ndarray
            Array of session identifiers.

        Returns
        -------
        List[Dict[str, Any]]
            List of dictionaries containing between-session motion records.
        """
        motion_records: List[Dict[str, Any]] = []
        if len(sessions) > 1:
            for i in range(len(sessions) - 1):
                session1 = sessions[i]
                session2 = sessions[i + 1]
                data1 = participant_data[participant_data["session"] == session1]
                data2 = participant_data[participant_data["session"] == session2]
                coords1 = self._extract_coordinates(data1)
                coords2 = self._extract_coordinates(data2)

                for idx1, run1 in enumerate(data1["run"]):
                    for idx2, run2 in enumerate(data2["run"]):
                        avg_motion = self._compute_average_motion(
                            coords1, idx1, idx2=idx2, coords2=coords2
                        )
                        motion_records.append(
                            {
                                "subjects": subjects,
                                "session1": session1,
                                "session2": session2,
                                "run1": run1,
                                "run2": run2,
                                "motion": avg_motion,
                                "type": "between-session",
                            }
                        )
        return motion_records

    def _extract_coordinates(self, data: pd.DataFrame) -> np.ndarray:
        """
        Extract coordinates for electrodes from the data.

        Parameters
        ----------
        data : pd.DataFrame
            Sensor data.

        Returns
        -------
        np.ndarray
            Numpy array of shape (n_runs, n_electrodes, 3) containing coordinates.
        """
        coord_columns = [
            f"{elec}_{axis}" for elec in self.electrodes for axis in ["x", "y", "z"]
        ]
        return data[coord_columns].values.reshape(-1, len(self.electrodes), 3)

    def _compute_average_motion(
        self,
        coords1: np.ndarray,
        idx1: int,
        idx2: Optional[int] = None,
        coords2: Optional[np.ndarray] = None,
    ) -> float:
        """
        Compute average motion between two sets of coordinates.

        Parameters
        ----------
        coords1 : np.ndarray
            Coordinates from the first data set.
        idx1 : int
            Index of the first coordinate set.
        idx2 : Optional[int], default=None
            Index of the second coordinate set.
        coords2 : Optional[np.ndarray], default=None
            Coordinates from the second data set.

        Returns
        -------
        float
            Average motion between the two coordinate sets.
        """
        if coords2 is None:
            coords2 = coords1
            idx2 = idx2 if idx2 is not None else idx1 + 1
        distances = [
            self.calculate_distance(coords1[idx1][j], coords2[idx2][j])
            for j in range(len(self.electrodes))
        ]
        return np.mean(distances)

    def plot_head_motion(self, figsize=PANEL_SIZE, *, modality_labels=None):
        """Draw the Figure 6b participant medians and consecutive-run measurements."""
        return plot_head_motion(self, figsize=figsize, modality_labels=modality_labels)

    def print_motion_statistics(self) -> None:
        """Summarize all measurements by taking one mean per participant (cm)."""
        for kind, data in self.head_motion.groupby("type", sort=False):
            means = data.groupby("subjects")["motion"].mean()
            print(
                f"{kind.capitalize()}: {len(data)} measurements, {len(means)} participants; "
                f"median {means.median():.3f} cm, mean {means.mean():.3f} cm, "
                f"std {means.std():.3f} cm"
            )


def plot_head_motion(
    analyzer,
    figsize=PANEL_SIZE,
    *,
    recorded_subjects=None,
    modality_labels=None,
    **layout,
):
    data = analyzer.head_motion
    within = (
        data.loc[data["type"] == "within-session"]
        .reindex(columns=["subjects", "session", "from_run", "run", "motion"])
        .rename(columns={"subjects": "subject"})
    )
    if recorded_subjects is None:
        recorded_subjects = set(analyzer.sensor_data["subjects"])
    # For display only, omit the 2.2885 cm point for sub-19, runs 07–08.
    # Use all displacements for the participant medians and reported statistics.
    omitted = (
        within["subject"].eq(19)
        & within["session"].eq("ses-meg")
        & within["from_run"].eq(7)
        & within["run"].eq(8)
        & within["motion"].gt(0.8)
    )
    return plot_subject_medians(
        within,
        "motion",
        ylabel="MEG head motion (cm)",
        color=COLOR_MEG,
        lower_ticks=[0, 0.2, 0.4, 0.6, 0.8],
        scatter_data=within.loc[~omitted],
        figsize=figsize,
        **layout,
        unavailable_measurements=recorded_subjects - set(within["subject"]),
        modality_labels=modality_labels,
    )


def analyze_head_motion(config):
    """Measure all successive MEG run pairs before any display exclusions."""
    recordings = config.source_bids_list
    meg_bids = [bp for bp in recordings if bp.datatype == "meg"]
    data_loader = SensorDataLoader(bids_list=meg_bids, electrodes=ELECTRODES)
    sensor_data = data_loader.load_sensor_positions()

    recorded = {int(bp.subject) for bp in meg_bids}
    eeg = {int(bp.subject) for bp in recordings if bp.datatype == "eeg"}
    analyzer = HeadMovementAnalyzer(
        sensor_data=sensor_data,
        electrodes=ELECTRODES,
        n_participants=len(recorded),
        results_dir=config.results_root / "basic-head",
        colors=[COLOR_MEG, COLOR_EEG],
        fontsize=20,
    )
    analyzer.compute_head_movement()
    return analyzer, recorded, eeg


def render_panel(config, *, table_path=None, **layout):
    """Render Figure 6b from the configured MEG runs."""
    analyzer, recorded, eeg = analyze_head_motion(config)
    analyzer.print_motion_statistics()
    if table_path is not None:
        analyzer.sensor_data.to_csv(table_path, index=False)
    return plot_head_motion(
        analyzer,
        recorded_subjects=recorded,
        modality_labels=single_modality_labels(recorded, eeg),
        **layout,
    )


if __name__ == "__main__":
    config = DataConfig()
    out = config.results_root / "basic-head"
    out.mkdir(parents=True, exist_ok=True)
    fig = render_panel(config, table_path=out / "MEG-head_motion.csv")
    save_quality_panel(fig, out / "MEG-head_motion")
    plt.close(fig)
