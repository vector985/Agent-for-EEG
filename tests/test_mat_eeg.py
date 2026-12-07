import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.io import savemat

from eeg_agent.clinical.contracts import ClinicalError, ProtocolConfig, QCConfig
from eeg_agent.clinical.ingest import ingest_metadata, ingest_recording, scan_catalog
from eeg_agent.clinical.mat_eeg import HS_CHANNELS
from eeg_agent.clinical.protocol import epoch_recording
from eeg_agent.clinical.qc import preprocess
from eeg_agent.clinical.workspaces import Workspaces


class MatAdapters(unittest.TestCase):
    def test_hs_archive_maps_trial_order_and_copies_only_the_member(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "data"
            root.mkdir()
            member = "sub-01/ses-02/eeg/sub-01_ses-02_task-motorimagery_run-01_eeg.mat"
            buffer = BytesIO()
            data = np.empty((11, 4352, 2))
            data[:, :, 0] = np.arange(11)[:, None] * 1e-6
            data[:, :, 1] = (np.arange(11) + 50)[:, None] * 1e-6
            config = np.empty((1, len(HS_CHANNELS)), dtype=[("labels", "O"), ("value", "O")])
            for i, name in enumerate(HS_CHANNELS):
                config[0, i] = (name, 1)
            savemat(buffer, {
                "EEGdata": data, "EEGdatalabel": np.array([[2], [1]]), "configuration_channel": config,
            })
            original = buffer.getvalue()
            with ZipFile(root / "sourcedata_v6.zip", "w") as archive:
                archive.writestr(member, original)
                archive.writestr("../" + member, original)
            record, = scan_catalog(root)[0]
            header = ingest_metadata(record)
            self.assertEqual(header.sample_breaks, (4352,))
            self.assertEqual(header.duration, 34)
            self.assertEqual(record.public()["format"], "MAT")
            eeg = ingest_recording(record, hash_sources=True)
            self.assertEqual(eeg.source_sha256, sha256(original).hexdigest())
            np.testing.assert_allclose(eeg.data_uv[:, 4352], np.arange(11) + 50)
            protocol = ProtocolConfig(mode="event_locked", alignment="stimulus_onset", baseline_window=(-1, 0))
            segments = epoch_recording(eeg, protocol).segments
            self.assertEqual([(s.condition, s.anchor) for s in segments], [
                ("right-hand-mi", 9 * 256), ("left-hand-mi", 26 * 256),
            ])
            workspace = Workspaces(root.parent / "app" / "clinical" / "workspaces.json", root)
            copied = workspace.copy_records("real", [record])
            exported, = (root / copied["folder"]).rglob("*.mat")
            self.assertEqual(copied["files"], 1)
            self.assertEqual(exported.read_bytes(), original)
            self.assertEqual(len(scan_catalog(root)[0]), 1)

    def test_wang_one_based_latency_and_boundary_protect_epoch_and_filter(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "sub-01_B_pre_01_eeg.mat"
            samples, frequency = 1000, 250
            grid = np.arange(samples) / frequency
            values = np.column_stack([np.sin(2 * np.pi * grid * hz) for hz in (8, 10)])
            with h5py.File(path, "w") as source:
                eeg = source.create_group("EEG")
                for key, value in {"srate": frequency, "nbchan": 2, "pnts": samples, "trials": 1}.items():
                    eeg[key] = [[value]]
                eeg["data"] = values
                refs = source.create_group("#refs#")
                labels = eeg.create_group("chanlocs").create_dataset("labels", (2, 1), dtype=h5py.ref_dtype)
                events = eeg.create_group("event")
                codes = events.create_dataset("type", (3,), dtype=h5py.ref_dtype)
                for group, target, strings in (("leads", labels, ("C3", "C4")),
                                                ("event", codes, ("2", "boundary", "3"))):
                    for index, name in enumerate(strings):
                        item = refs.create_dataset(group + str(index), data=np.array(list(map(ord, name)), dtype="u2"))
                        item.attrs["MATLAB_class"] = np.bytes_("char")
                        target[index] = item.ref
                events["latency"] = [480, 500.5, 751]
                events["duration"] = [0, 75, 0]
            record, = scan_catalog(path.parent)[0]
            self.assertEqual(record.session_id, "pre")
            eeg = ingest_recording(record)
            np.testing.assert_array_equal(eeg.data_uv, values.T)
            self.assertEqual(eeg.sample_breaks, (500,))
            self.assertEqual([event.onset_s for event in eeg.events], [479 / 250, 3.0])
            config = ProtocolConfig(
                mode="event_locked", alignment="stimulus_onset",
                baseline_window=(-0.25, 0), analysis_window=(0, 0.2),
            )
            plan = epoch_recording(eeg, config)
            self.assertEqual([segment.condition for segment in plan.segments], ["sixth-finger-mi"])
            self.assertIn("断点", plan.rejected[0]["reason"])
            filtered, _ = preprocess(eeg, QCConfig(bandpass=(1, 40), line_noise_ratio=None))
            sample = eeg.data_uv.copy()
            sample[:, 500:] *= 200
            modified, _ = preprocess(replace(eeg, data_uv=sample), QCConfig(bandpass=(1, 40), line_noise_ratio=None))
            np.testing.assert_array_equal(filtered.data_uv[:, :500], modified.data_uv[:, :500])

    def test_wang_refuses_external_signal_dataset(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "sub-01_B_pre_01_eeg.mat"
            with h5py.File(path, "w") as source:
                eeg = source.create_group("EEG")
                for key, value in {"srate": 250, "nbchan": 2, "pnts": 1000, "trials": 1}.items():
                    eeg[key] = [[value]]
                eeg["data"] = h5py.ExternalLink("external.h5", "/signals")
            record, = scan_catalog(path.parent)[0]
            with self.assertRaises(ClinicalError):
                ingest_recording(record)
