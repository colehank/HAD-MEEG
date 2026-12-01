from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd
from mne_bids import BIDSPath
from mne_bids import get_entity_vals
from pydantic import DirectoryPath
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator
from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict


def _get_project_root() -> Path:
    """Find project root by looking for pyproject.toml."""
    current = Path(__file__).resolve().parent
    while current != current.parent:
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    return Path.cwd()


PROJECT_ROOT = _get_project_root()
ENV_FILE = PROJECT_ROOT / ".env"
RESOURCES_ROOT = PROJECT_ROOT / "resources"


class AnalyseConfig(BaseSettings):
    random_state: int = Field(default=42)
    use_cuda: bool = Field(default=False)
    n_jobs: int = Field(default=1)

    model_config = SettingsConfigDict(
        env_prefix="ANALYSE_",
        env_file=ENV_FILE,
        case_sensitive=False,
        extra="ignore",
    )


class PlotConfig(BaseSettings):
    font_size: int = Field(default=12)
    font_file: str = Field(default="Helvetica.ttc")
    colormap: str = Field(default="Spectral")

    model_config = SettingsConfigDict(
        env_prefix="PLOT_",
        env_file=ENV_FILE,
        case_sensitive=False,
        extra="ignore",
    )

    @cached_property
    def font_path(self) -> Path:
        return RESOURCES_ROOT / "font" / self.font_file

    @cached_property
    def colors(self) -> dict[tuple]:
        import matplotlib

        cmap = matplotlib.colormaps.get_cmap(self.colormap)
        colors = [cmap(i / (10 - 1)) for i in range(10)]
        return {"meg": colors[2], "eeg": colors[-3]}


class DataConfig(BaseSettings):
    """Configuration for M/EEG BIDS dataset."""

    bids_root: DirectoryPath
    derivatives_root: Path | None = None
    results_root: Path | None = None

    subjects: list[str] = Field(default_factory=list)
    sessions: list[str | None] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    runs: list[str] = Field(default_factory=list)

    datatypes: list[str] = Field(default_factory=lambda: ["meg", "eeg"])
    meg_raw_extension: str | None = None
    eeg_raw_extension: str | None = None

    model_config = SettingsConfigDict(
        env_prefix="MEEG_",
        env_file=ENV_FILE,
        case_sensitive=False,
        extra="ignore",
    )

    # ---------- validators ----------

    @field_validator("derivatives_root", mode="before")
    @classmethod
    def set_default_derivatives_root(cls, v, info):
        """If derivatives_root is not set, default to bids_root/derivatives. Create if not exists."""
        if v is None:
            bids_root = info.data.get("bids_root")
            if not bids_root:
                return None
            v = Path(bids_root) / "derivatives"
        else:
            v = Path(v)

        # Create directory if it doesn't exist
        v.mkdir(parents=True, exist_ok=True)
        return v

    @field_validator("results_root", mode="before")
    @classmethod
    def set_default_results_root(cls, v, info):
        """If results_root is not set, default to bids_root../HAD-MEEG_results. Create if not exists."""
        if v is None:
            bids_root = info.data.get("bids_root")
            if not bids_root:
                return None
            v = Path(bids_root).parent / "HAD-MEEG_results"
        else:
            v = Path(v)

        # Create directory if it doesn't exist
        v.mkdir(parents=True, exist_ok=True)
        return v

    @model_validator(mode="after")
    def auto_fill_entities(self):
        """Auto-fill subjects, sessions, tasks, and runs if they are not set."""
        if not self.subjects:
            self.subjects = get_entity_vals(self.bids_root, "subject")

        if not self.sessions:
            sessions = get_entity_vals(self.bids_root, "session")
            self.sessions = sessions or [None]

        if not self.tasks:
            self.tasks = get_entity_vals(self.bids_root, "task")

        if not self.runs:
            self.runs = get_entity_vals(self.bids_root, "run")

        return self

    @cached_property
    def source(self) -> dict[str, dict[str | None, list[BIDSPath]]]:
        """Find and cache the source BIDSPaths based on the configuration."""
        return self._find_source()

    @cached_property
    def source_df(self) -> pd.DataFrame:
        """Create a DataFrame summarizing the source BIDSPaths."""
        rows: list[dict[str, Any]] = []
        for sub, ses_dic in self.source.items():
            for ses, bp_list in ses_dic.items():
                for bp in bp_list:
                    prep = self.preprocessed_path(bp)
                    if not prep.is_file():
                        continue
                    rows.append(
                        {
                            "subject": sub,
                            "session": ses,
                            "task": bp.task,
                            "run": bp.run,
                            "datatype": bp.datatype,
                            "raw": str(bp.fpath),
                            "preprocessed": str(prep),
                        },
                    )

        # Handle empty rows case - create DataFrame with proper columns
        if not rows:
            return pd.DataFrame(
                columns=[
                    "subject",
                    "session",
                    "task",
                    "run",
                    "datatype",
                    "raw",
                    "preprocessed",
                    "epochs",
                ]
            )

        df = pd.DataFrame(rows)
        df["epochs"] = df.apply(
            lambda row: str(
                self.derivatives_root
                / "epochs"
                / f"sub-{row['subject']}_epo_{row['datatype']}.fif"
            ),
            axis=1,
        )
        return df

    @cached_property
    def preprocessed(self) -> dict:
        to_return = {}
        source = self.source
        for sub in source:
            to_return[sub] = {}
            for ses in source[sub]:
                paths = (self.preprocessed_path(bids) for bids in source[sub][ses])
                to_return[sub][ses] = [path for path in paths if path.is_file()]
        return to_return

    def preprocessed_path(self, bids: BIDSPath) -> Path:
        """Resolve both the published and pipeline-written layouts for the same run."""
        folder = self.derivatives_root / "preproc" / f"sub-{bids.subject}"
        name = f"{bids.basename}_preproc_{bids.datatype}.fif"
        published = folder / name
        generated = folder / f"ses-{bids.session}" / bids.datatype / name
        if published.is_file() or not generated.is_file():
            return published
        return generated

    def raw_path(self, *, subject, session, task, run, datatype) -> BIDSPath:
        return BIDSPath(
            root=self.bids_root,
            subject=subject,
            session=session,
            task=task,
            run=run,
            datatype=datatype,
            extension=self._get_extension_for_datatype(datatype),
        )

    @cached_property
    def epoched(self) -> dict:
        to_return = {}
        epo_dir = self.derivatives_root / "epochs"
        for sub in self.subjects:
            to_return[sub] = {}
            if "meg" in self.source[sub].keys():
                fp_meg = epo_dir / f"sub-{sub}_epo_meg.fif"
                if fp_meg.exists():
                    to_return[sub]["meg"] = fp_meg
            if "eeg" in self.source[sub].keys():
                fp_eeg = epo_dir / f"sub-{sub}_epo_eeg.fif"
                if fp_eeg.exists():
                    to_return[sub]["eeg"] = fp_eeg
        return to_return

    @cached_property
    def source_bids_list(self) -> list[BIDSPath]:
        """Create a list of all source BIDSPaths."""
        bids_list: list[BIDSPath] = []
        for ses_dic in self.source.values():
            for bp_list in ses_dic.values():
                bids_list.extend(bp_list)
        return bids_list

    @cached_property
    def detailed_events(self) -> dict[str, Path]:
        to_return = {}
        events_dir = self.derivatives_root / "detailed_events"
        for sub in self.subjects:
            fp = events_dir / f"sub-{sub}_events.tsv"
            if fp.exists():
                to_return[sub] = fp
        return to_return

    def _find_source(self) -> dict[str, dict[str | None, list[BIDSPath]]]:
        """Find all BIDSPaths matching the configured subjects, sessions, tasks, runs, and datatypes."""
        result: dict[str, dict[str | None, list[BIDSPath]]] = {}

        for sub in self.subjects:
            result[sub] = {}
            for ses in self.sessions:
                result[sub][ses] = []
                for task in self.tasks:
                    for run in self.runs:
                        for datatype in self.datatypes:
                            bp = self.raw_path(
                                subject=sub,
                                session=ses,
                                task=task,
                                run=run,
                                datatype=datatype,
                            )
                            if bp.fpath.exists():
                                result[sub][ses].append(bp)
        return result

    def _get_extension_for_datatype(self, datatype: str) -> str | None:
        """Get the file extension for the given datatype."""
        if datatype == "meg":
            return self.meg_raw_extension
        if datatype == "eeg":
            return self.eeg_raw_extension
        return None
