import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import mne
import numpy as np
import pyedflib
from scipy import signal
from scipy.integrate import trapezoid

from benchmarks.run import Replay
from eeg_agent.cli import constraints_for, execute, make_config
from eeg_agent.engine import Run
from eeg_agent.fixtures import make_bdf
from eeg_agent.model import Chat, schemas
from eeg_agent.science import read_power
from eeg_agent.workflow import erp_reference, reference, step


class Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.source = make_bdf(cls.root / "alpha.bdf")
        cls.demo = cls.run_case("demo", reference())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def run_case(cls, label, recipe, source=None, **options):
        config = {"strategy": "reference", "recipe": recipe, **options}
        run = Run(cls.root / label, make_config(source or cls.source, **config))
        execute(run)
        return run

    @staticmethod
    def artifact(run, tool):
        return next(item for item in run.artifacts().values() if item["tool"] == tool)

    def test_physical_power_and_line_suppression(self):
        self.assertEqual(self.demo.get("status"), "success")
        cli = subprocess.run(
            [sys.executable, "-m", "eeg_agent", "status", str(self.demo.directory)],
            env={**os.environ, "PYTHONIOENCODING": "gbk"},
            capture_output=True,
            check=True,
            timeout=30,
        )
        self.assertEqual(json.loads(cli.stdout)["status"], "success")
        raw = self.artifact(self.demo, "import_recording")
        filtered = self.artifact(self.demo, "notch")
        self.assertEqual(raw["metadata"]["annotation_count"], 1)
        self.assertEqual(raw["metadata"]["sfreq"], 256)
        self.assertEqual(
            self.artifact(self.demo, "welch")["metadata"]["peak_hz"], [10.0] * 4
        )
        rows = read_power(self.demo.path(self.artifact(self.demo, "bandpower")))
        np.testing.assert_allclose(
            [float(row["power"]) for row in rows],
            np.array([20, 25, 30, 35]) ** 2 / 2,
            rtol=0.05,
        )
        levels = []
        for item in (raw, filtered):
            source = mne.io.read_raw_fif(
                self.demo.path(item) / "recording_raw.fif",
                preload=False,
                verbose="ERROR",
            )
            f, psd = signal.welch(
                source.get_data(start=256, stop=4864), 256, nperseg=512
            )
            mask = (f >= 49) & (f <= 51)
            levels.append(trapezoid(psd[:, mask], f[mask], axis=-1))
        self.assertTrue(np.all(10 * np.log10(levels[0] / levels[1]) >= 20))

    def test_no_notch_and_nyquist(self):
        raw = self.run_case("skip", reference(None, channels=["Oz", "Fp1"]))
        self.assertEqual(raw.get("status"), "success")
        self.assertNotIn("notch", {item["tool"] for item in raw.artifacts().values()})
        self.assertEqual(
            [
                row["channel"]
                for row in read_power(
                    self.demo.path(self.artifact(self.demo, "bandpower"))
                )
            ],
            ["Fp1", "Fp2", "Cz", "Oz"],
        )
        self.assertEqual(
            self.artifact(raw, "bandpower")["metadata"]["channels"], ["Oz", "Fp1"]
        )
        self.assertEqual(self.artifact(raw, "welch")["metadata"]["peak_hz"], [50, 50])
        slow = make_bdf(self.root / "slow.bdf", 80)
        self.assertEqual(
            self.run_case("nyquist", reference(), source=slow).get("outcome")["error"][
                "code"
            ],
            "nyquist",
        )

    def test_process_recovery_at_publication_and_commit(self):
        clean_csv = (
            self.demo.path(self.artifact(self.demo, "bandpower")) / "bandpower.csv"
        )
        clean_png = self.demo.path(self.artifact(self.demo, "plot")) / "bandpower.png"
        for point in ("before", "after_publish", "after_commit"):
            with self.subTest(point=point):
                directory = self.root / point
                cmd = [
                    sys.executable,
                    "-m",
                    "eeg_agent",
                    "analyze",
                    str(self.source),
                    "--run-dir",
                    str(directory),
                    "--interrupt",
                    point,
                ]
                stopped = subprocess.run(
                    cmd, capture_output=True, timeout=60, check=False
                )
                self.assertEqual(stopped.returncode, 86, stopped.stderr)
                run = Run(directory)
                pre = {item["tool"]: item for item in run.artifacts().values()}
                self.assertEqual(run.get("status"), "running")
                self.assertEqual(execute(run)["status"], "success")
                for tool in ("welch", "bandpower"):
                    self.assertEqual(self.artifact(run, tool), pre[tool])
                    self.assertEqual(
                        sum(
                            e["event"] == "commit" and e["tool"] == tool
                            for e in run.events()
                        ),
                        1,
                    )
                self.assertEqual(
                    (
                        run.path(self.artifact(run, "bandpower")) / "bandpower.csv"
                    ).read_bytes(),
                    clean_csv.read_bytes(),
                )
                self.assertEqual(
                    (
                        run.path(self.artifact(run, "plot")) / "bandpower.png"
                    ).read_bytes(),
                    clean_png.read_bytes(),
                )
                self.assertEqual(
                    sum(
                        e["event"] == "commit" and e["tool"] == "plot"
                        for e in run.events()
                    ),
                    1,
                )

    def test_corrupted_artifact_is_recomputed(self):
        run = self.run_case("repair", reference())
        record = self.artifact(run, "welch")
        (run.path(record) / "psd.npz").write_bytes(b"corrupt")
        self.assertEqual(execute(run)["status"], "success")
        self.assertNotEqual(self.artifact(run, "welch")["path"], record["path"])
        self.assertTrue(any(event["event"] == "repair" for event in run.events()))

    def test_tool_protocol_and_science_contract(self):
        recipe = reference(None, channels=["Fp1"])
        request = "不做陷波，对 Fp1 给出 8–13 Hz 绝对功率和柱状图"
        run = Run(
            self.root / "agent",
            make_config(
                self.source,
                strategy="verified",
                instruction=request,
                constraints=constraints_for(request),
                recipe=recipe,
            ),
        )
        observed = []
        replay = Replay(recipe)

        def transport(payload):
            observed.append(payload)
            return replay(payload)

        self.assertEqual(
            execute(run, chat=Chat({}, transport=transport))["status"], "success"
        )
        self.assertEqual(len(schemas()), 14)
        self.assertTrue(
            all(payload["thinking"] == {"type": "disabled"} for payload in observed)
        )
        self.assertNotIn(str(self.source), str(observed))
        self.assertNotIn("synthetic marker", str(observed))
        calls = run.get("dialogue")
        self.assertEqual(
            {msg["tool_call_id"] for msg in calls if msg["role"] == "tool"},
            {call["id"] for msg in calls for call in msg.get("tool_calls", [])},
        )
        with run.lock:
            response = run.call(
                "notch", {"source": self.artifact(run, "import_recording")["id"]}
            )
        self.assertEqual(response["error"]["code"], "task_conflict")

    def test_verified_request_rejects_unfulfilled_channel_and_power_constraints(self):
        absolute = reference(None)
        cases = [
            ("channels", "仅用 Cz，计算 8–13 Hz 绝对功率。", "incomplete"),
            (
                "units",
                "计算所有 EEG 通道 8–13 Hz 相对功率，以 1–45 Hz 为分母。",
                "task_conflict",
            ),
        ]
        for label, request, error in cases:
            with self.subTest(label=label):
                run = Run(
                    self.root / label,
                    make_config(
                        self.source,
                        strategy="verified",
                        instruction=request,
                        constraints=constraints_for(request),
                        replan=False,
                    ),
                )
                outcome = execute(run, chat=Chat({}, transport=Replay(absolute)))
                self.assertEqual(outcome["status"], "failed")
                self.assertEqual(outcome["error"]["code"], error)
        relative = reference(None, channels=["Cz"])
        next(item for item in relative if item["tool"] == "bandpower")["arguments"][
            "relative"
        ] = [1, 45]
        request = "仅用 Cz，计算 8–13 Hz 相对功率，以 1–45 Hz 为分母，画柱状图。"
        run = Run(
            self.root / "relative",
            make_config(
                self.source,
                strategy="verified",
                instruction=request,
                constraints=constraints_for(request),
            ),
        )
        self.assertEqual(
            execute(run, chat=Chat({}, transport=Replay(relative)))["status"], "success"
        )
        rows = read_power(run.path(self.artifact(run, "bandpower")))
        self.assertEqual(
            [(row["channel"], row["unit"]) for row in rows], [("Cz", "fraction")]
        )

    def test_incomplete_erp_request_asks_for_clarification_before_model(self):
        request = "比较 N400 一致与不一致条件的 ERP，并检验差异。"
        run = Run(
            self.root / "unknown-erp",
            make_config(
                self.source,
                strategy="verified",
                instruction=request,
                constraints=constraints_for(request),
            ),
        )
        # No model configuration or mock. The decision must precede model setup.
        self.assertEqual(execute(run)["status"], "clarification")
        self.assertFalse(run.artifacts())

    def test_erp_cli_baseline_contrast_and_rejection(self):
        source = self.root / "annotated.bdf"
        signal_uv = np.full(256 * 10, 4.0)
        for second, amplitude in [(2, 8.0), (4, 8.0), (6, 2.0), (8, 2.0)]:
            signal_uv[second * 256 : second * 256 + 32] += amplitude
        with pyedflib.EdfWriter(
            str(source), 1, file_type=pyedflib.FILETYPE_BDFPLUS
        ) as writer:
            writer.setSignalHeader(
                0,
                {
                    "label": "EEG Cz",
                    "dimension": "uV",
                    "sample_frequency": 256,
                    "physical_min": -100,
                    "physical_max": 100,
                    "digital_min": -8388608,
                    "digital_max": 8388607,
                    "transducer": "synthetic",
                    "prefilter": "",
                },
            )
            writer.writeSamples([signal_uv])
            for second, label in [
                (2, "stim/A"),
                (4, "stim/A"),
                (6, "stim/B"),
                (8, "stim/B"),
            ]:
                writer.writeAnnotation(second, 0, label)
            writer.writeAnnotation(3.95, 0.1, "BAD synthetic")
        directory = self.root / "erp-cli"
        cli = subprocess.run(
            [
                sys.executable,
                "-m",
                "eeg_agent",
                "erp",
                str(source),
                "--condition",
                "stim/A",
                "--condition",
                "stim/B",
                "--window",
                "-0.125",
                "0.125",
                "--baseline",
                "-0.125",
                "-0.0625",
                "--channel",
                "Cz",
                "--run-dir",
                str(directory),
            ],
            capture_output=True,
            check=True,
            timeout=30,
        )
        self.assertEqual(json.loads(cli.stdout)["status"], "success")
        run = Run(directory)
        epochs = self.artifact(run, "epoch")
        self.assertEqual(epochs["metadata"]["event_counts"], {"stim/A": 2, "stim/B": 2})
        self.assertEqual(
            epochs["metadata"]["retained_counts"], {"stim/A": 1, "stim/B": 2}
        )
        average = self.artifact(run, "erp")
        with np.load(run.path(average) / "erp.npz") as data:
            at_zero = np.flatnonzero(data["times"] == 0)[0]
            np.testing.assert_allclose(
                data["amplitude"][:, 0, at_zero] * 1e6, [8, 2, 6], atol=0.001
            )
            np.testing.assert_allclose(data["amplitude"][:, 0, 0], 0, atol=1e-9)
        self.assertTrue(
            (run.path(self.artifact(run, "plot")) / "erp_waveform.png").is_file()
        )
        invalid = self.run_case(
            "missing-event",
            erp_reference(["stim"], -0.125, 0.125, None, "Cz"),
            source=source,
        )
        self.assertEqual(invalid.get("outcome")["error"]["code"], "missing_events")

    def test_mixed_rates_status_and_annotations_survive_fif(self):
        source = self.root / "mixed.bdf"
        headers = []
        values = []
        for name, fs, units, low, high in (
            ("EEG Fp1", 256, "uV", -200, 200),
            ("EEG Fp2", 128, "uV", -200, 200),
            ("Status", 256, "", 0, 255),
        ):
            headers.append(
                {
                    "label": name,
                    "dimension": units,
                    "sample_frequency": fs,
                    "physical_min": low,
                    "physical_max": high,
                    "digital_min": -8388608,
                    "digital_max": 8388607,
                    "transducer": "",
                    "prefilter": "",
                }
            )
            if name != "Status":
                values.append(20 * np.sin(2 * np.pi * 10 * np.arange(4 * fs) / fs))
            else:
                status = np.zeros(4 * fs)
                status[fs : fs + 10] = 40
                values.append(status)
        with pyedflib.EdfWriter(
            str(source), len(headers), file_type=pyedflib.FILETYPE_BDFPLUS
        ) as writer:
            writer.setSignalHeaders(headers)
            writer.writeSamples(values)
            writer.writeAnnotation(1.25, 0.1, "local test event")
        run = self.run_case("mixed", reference(None), source=source)
        record = self.artifact(run, "import_recording")
        metadata = record["metadata"]
        self.assertEqual(metadata["source_sampling_hz"]["EEG Fp2"], 128.0)
        self.assertEqual(metadata["sfreq"], 256.0)
        self.assertEqual(metadata["channel_types"]["Status"], "stim")
        self.assertEqual(metadata["channels"], ["Fp1", "Fp2"])
        raw = mne.io.read_raw_fif(
            run.path(record) / "recording_raw.fif", preload=False, verbose="ERROR"
        )
        self.assertEqual(raw.annotations.description.tolist(), ["local test event"])
        self.assertGreater(np.ptp(raw.get_data(picks=["Status"])), 0)
        np.testing.assert_allclose(
            np.max(np.abs(raw.get_data(picks=["Fp1"]))), 20e-6, rtol=0.01
        )

    def test_topography_with_explicit_montage(self):
        recipe = reference(None, montage="standard_1020")
        recipe[-1] = step("figure", "plot", "power", kind="topography")
        self.assertEqual(self.run_case("topography", recipe).get("status"), "success")

    def test_edf_date_outside_fif_range(self):
        source = self.root / "shifted-date.edf"
        header = {
            "label": "EEG Cz",
            "dimension": "uV",
            "sample_frequency": 256,
            "physical_min": -200,
            "physical_max": 200,
            "digital_min": -32768,
            "digital_max": 32767,
            "transducer": "",
            "prefilter": "",
        }
        with pyedflib.EdfWriter(
            str(source), 1, file_type=pyedflib.FILETYPE_EDFPLUS
        ) as writer:
            writer.setStartdatetime(datetime(2074, 1, 1))
            writer.setSignalHeaders([header])
            writer.writeSamples([20 * np.sin(2 * np.pi * 10 * np.arange(1024) / 256)])
            writer.writeAnnotation(1.25, 0.1, "test marker")
        run = self.run_case("shifted-date", reference(None), source=source)
        self.assertEqual(run.get("status"), "success")
        record = self.artifact(run, "import_recording")
        self.assertTrue(
            any("32-bit" in note for note in record["metadata"]["warnings"])
        )
        raw = mne.io.read_raw_fif(
            run.path(record) / "recording_raw.fif", preload=False, verbose="ERROR"
        )
        self.assertIsNone(raw.info["meas_date"])
        np.testing.assert_allclose(raw.annotations.onset, [1.25])


if __name__ == "__main__":
    unittest.main()
