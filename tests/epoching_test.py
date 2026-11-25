import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd
from mne.transforms import Transform

from src.epo import Epocher


class TestRunAlignment(unittest.TestCase):
    def test_current_run_is_mapped_to_selected_reference(self):
        data = np.array([[2.0, 5.0, 7.0], [11.0, 13.0, 17.0]])
        files = [
            f"sub-01_ses-meg_task-action_run-{i:02d}_preproc_meg.fif" for i in (2, 3, 1)
        ]
        with TemporaryDirectory() as temp:
            epocher = Epocher(
                SimpleNamespace(
                    source_df=pd.DataFrame(
                        {"subject": "01", "datatype": "meg", "preprocessed": files}
                    ),
                    detailed_events={},
                    derivatives_root=Path(temp),
                )
            )
        self.assertEqual(epocher.preped_fps["01"]["meg"], sorted(files))
        runs = []
        for index in range(3):
            info = mne.create_info(["M1", "M2"], 250, "mag")
            transform = np.eye(4)
            transform[0, 3] = index / 100
            info["dev_head_t"] = Transform("meg", "head", transform)
            runs.append(mne.io.RawArray(data * (index + 1), info, verbose=False))
        reference = runs[1]
        runs[2].reorder_channels(["M2", "M1"])
        matrix = np.array([[0.3, 0.7], [0.8, 0.2]])

        with patch.object(
            mne.forward, "_map_meg_or_eeg_channels", return_value=matrix
        ) as make_map:
            epocher._align_meg_head(runs, ref_idx=1)

        self.assertEqual(make_map.call_count, 2)
        for call, index in zip(make_map.call_args_list, [0, 2], strict=True):
            self.assertIs(call.kwargs["info_from"], runs[index].info)
            self.assertIs(call.kwargs["info_to"], reference.info)
            self.assertEqual(runs[index].ch_names, reference.ch_names)
            np.testing.assert_allclose(
                runs[index].get_data(), matrix @ (data * (index + 1))
            )
            np.testing.assert_array_equal(
                runs[index].info["dev_head_t"]["trans"],
                reference.info["dev_head_t"]["trans"],
            )
        np.testing.assert_array_equal(reference.get_data(), 2 * data)
