from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.config import DataConfig


class TestPreprocessedDiscovery(TestCase):
    def test_missing_preproc_does_not_shift_run_pairs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_dir = root / "raw/sub-01/ses-meg/meg"
            raw_dir.mkdir(parents=True)
            for run in ("01", "02", "03"):
                (raw_dir / f"sub-01_ses-meg_task-action_run-{run}_meg.fif").touch()

            derivatives = root / "derivatives"
            published = derivatives / "preproc/sub-01"
            generated = published / "ses-meg/meg"
            generated.mkdir(parents=True)
            paths = [
                published / "sub-01_ses-meg_task-action_run-02_preproc_meg.fif",
                generated / "sub-01_ses-meg_task-action_run-03_preproc_meg.fif",
            ]
            for path in paths:
                path.touch()

            config = DataConfig(
                bids_root=root / "raw",
                derivatives_root=derivatives,
                results_root=root / "results",
                meg_raw_extension=".fif",
                subjects=["01"],
                sessions=["meg"],
                tasks=["action"],
                runs=["01", "02", "03"],
                datatypes=["meg"],
            )

            self.assertEqual(config.preprocessed["01"]["meg"], paths)
            self.assertEqual(config.source_df["run"].tolist(), ["02", "03"])
            self.assertEqual(
                config.source_df["preprocessed"].tolist(), list(map(str, paths))
            )
