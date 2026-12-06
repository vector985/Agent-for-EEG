import json
import tempfile
import time
import unittest
import weakref
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eeg_agent.clinical.contracts import (
    TOOL_CONTRACTS,
    ClinicalError,
    ConnectivityConfig,
    PipelineConfig,
    ProtocolConfig,
    QCConfig,
    StatsConfig,
    TimeFrequencyConfig,
)
from eeg_agent.clinical.demo import demo_catalog
from eeg_agent.clinical.features import (
    compute_connectivity,
    compute_erp,
    compute_timefreq_erd_ers,
)
from eeg_agent.clinical.ingest import EEGEvent, ingest_recording, record_version, scan_catalog
from eeg_agent.clinical.pipeline import execute_pipeline
from eeg_agent.clinical.protocol import epoch_recording, unique_samples
from eeg_agent.clinical.qc import audit_epochs, preprocess
from eeg_agent.clinical.statistics import clinical_statistics
from eeg_agent.clinical.waveform import read_waveforms, write_waveforms
from eeg_agent.web import create_app


class ClinicalWorkbench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.fixture.cleanup)
        cls.root = Path(cls.fixture.name)
        cls.records = demo_catalog(cls.root / "demo")
        cls.first = ingest_recording(cls.records[0])

    def test_batch_releases_waveforms_and_checks_versions_before_reading(self):
        previously_loaded = []

        def track(*args, **kwargs):
            self.assertTrue(all(item() is None for item in previously_loaded))
            eeg = ingest_recording(*args, **kwargs)
            previously_loaded.append(weakref.ref(eeg.data_uv))
            return eeg

        with patch("eeg_agent.clinical.pipeline.ingest_recording", side_effect=track):
            payload = execute_pipeline(self.records[:2], "", PipelineConfig(), self.root / "batch")
        self.assertEqual(payload["state"], "complete")
        self.assertEqual(len(previously_loaded), 2)
        self.assertTrue(all(ref() is None for ref in previously_loaded))

        frozen = record_version(self.records[0])
        frozen["files"][0][0] += 1
        with patch("eeg_agent.clinical.ingest._header") as header:
            with self.assertRaisesRegex(ClinicalError, "源文件已变化"):
                ingest_recording(self.records[0], expected_version=frozen)
            header.assert_not_called()

    def test_formats_and_explicit_metadata_joins(self):
        dataset = self.root / "data"
        dataset.mkdir()
        source = dataset / "subject01before.bdf"
        source.write_bytes(self.records[0].path.read_bytes())
        events = dataset / "subject01before_events.tsv"
        events.write_text(
            "onset\tduration\ttrial_type\tcondition\n4.0\t0\tleft-task\thand-left\n",
            encoding="utf-8",
        )
        (dataset / "participants.tsv").write_text(
            "participant_id\tgroup\nS01\tgroup-x\n", encoding="utf-8"
        )
        (record,), _ = scan_catalog(dataset)
        self.assertEqual(
            (record.subject_id, record.session_id, record.group),
            ("S01", "pre", "group-x"),
        )
        eeg = ingest_recording(record)
        self.assertEqual(eeg.metadata()["signal_unit"], "µV")
        self.assertEqual(eeg.sfreq, 256)
        self.assertEqual(eeg.channels.count("C3"), 1)
        self.assertNotIn("path", eeg.metadata())
        self.assertEqual(
            [
                event.condition
                for event in eeg.events
                if event.onset_s == 4 and event.label == "left-task"
            ],
            ["hand-left"],
        )

    def test_four_modes_and_quality_reasons(self):
        prep, initial = preprocess(self.first, QCConfig())
        locked = ProtocolConfig(
            mode="event_locked", alignment="stimulus_onset", baseline_window=(-0.5, 0)
        )
        proposed = epoch_recording(self.first, locked)
        self.assertEqual(len(proposed.segments), 8)
        self.assertEqual(proposed.segments[0].anchor, 1024)
        retained, audit = audit_epochs(prep, proposed, QCConfig(), initial)
        self.assertEqual((audit["raw_trials"], audit["retained_trials"]), (8, 7))
        self.assertIn("眼电伪迹", audit["trial_exclusions"][0]["reason"])
        self.assertEqual(unique_samples(retained) / prep.sfreq, 14)
        interval = epoch_recording(
            self.first,
            ProtocolConfig(
                mode="interval", start_event="left-task", end_event="task-end"
            ),
        )
        self.assertEqual(len(interval.segments), 4)
        sliding = epoch_recording(
            self.first, ProtocolConfig(mode="sliding", window_seconds=4, step_seconds=2)
        )
        self.assertEqual(len(sliding.segments), 17)
        self.assertEqual(unique_samples(sliding.segments) / prep.sfreq, 36)
        rest = epoch_recording(
            replace(self.first, events=()),
            ProtocolConfig(mode="resting", rest_condition="eyes_closed"),
        )
        self.assertTrue(all(row.condition == "闭眼静息" for row in rest.segments))

    def test_qc_drop_interpolation_and_referencing(self):
        data = self.first.data_uv.copy()
        data[self.first.channels.index("C4")] = 0
        eeg = replace(self.first, data_uv=data)
        dropped, audit = preprocess(eeg, QCConfig(reference="mastoid"))
        quality = {row["channel"]: row for row in audit["raw_signal_quality"]}
        self.assertEqual(quality["C4"], {"channel": "C4", "rms_uv": 0.0,
                                        "flat_ratio": 1.0, "extrema_ratio": 1.0})
        raw = data[eeg.channels.index("C3")]
        self.assertAlmostEqual(quality["C3"]["rms_uv"], np.sqrt(np.mean(raw ** 2)))
        self.assertNotIn("C4", dropped.channels)
        self.assertIn("C4", [entry["channel"] for entry in audit["channel_actions"]])
        self.assertIn("M1 / M2", dropped.reference)
        cleaned, log = preprocess(
            eeg, QCConfig(reference="car", bad_channel_policy="interpolate")
        )
        self.assertIn("C4", cleaned.channels)
        self.assertEqual(log["interpolated_channels"], 1)

    def test_targeted_artifact_qc_preserves_broad_and_eog_vetoes(self):
        config = QCConfig(notch_hz=None)
        prepared, meta = preprocess(self.first, config)
        signal = np.zeros_like(prepared.data_uv)
        plan = epoch_recording(prepared, ProtocolConfig(mode="sliding"))
        first, second, third, fourth = plan.segments[:4]
        c3 = prepared.channels.index("C3")
        off_target = next(i for i, kind in enumerate(prepared.channel_types) if kind == "eeg" and i != c3)
        eeg_indices = [i for i, kind in enumerate(prepared.channel_types) if kind == "eeg"]
        eog = prepared.channel_types.index("eog")
        signal[off_target, first.bounds[0]] = 300
        signal[c3, second.bounds[0]] = 160
        signal[[i for i in eeg_indices if i != c3][: (len(eeg_indices)+1)//2], third.bounds[0]] = 170
        signal[eog, fourth.bounds[0]] = 170
        prepared = replace(prepared, data_uv=signal)
        _, strict = audit_epochs(
            prepared, plan, config.model_copy(update={"artifact_scope":"all_eeg"}), meta, analysis_channels=["C3"],
        )
        kept, scoped = audit_epochs(prepared, plan, config, meta, analysis_channels=["C3"])
        self.assertEqual(scoped["retained_trials"], strict["retained_trials"] + 1)
        self.assertIn(first, kept)
        excluded = {row["trial"]: row["reason"] for row in scoped["trial_exclusions"]}
        self.assertIn("C3", excluded[second.id])
        self.assertIn("广泛污染", excluded[third.id])
        self.assertIn("眼电伪迹", excluded[fourth.id])
        self.assertEqual(scoped["artifact_audit"]["tested_eeg_channels"], ["C3"])
        self.assertEqual(scoped["artifact_audit"]["retained_with_off_target_artifact"][0]["trial"], first.id)

    def test_line_noise_uses_the_residual_and_preserves_excluded_raw_waveforms(self):
        samples = np.arange(self.first.data_uv.shape[1]) / self.first.sfreq
        wave = self.first.data_uv.copy()
        c3, c4, f3 = (self.first.channels.index(name) for name in ("C3", "C4", "F3"))
        wave[c3] += 120 * np.sin(2 * np.pi * 50 * samples)
        wave[c4] += 120 * np.sin(2 * np.pi * 50.65 * samples)
        wave[f3] = 0
        original = wave.copy()
        raw = replace(self.first, data_uv=wave)
        prepared, audit = preprocess(raw, QCConfig())
        measured = {item["channel"]: item for item in audit["line_noise"]["channels"]}
        self.assertTrue(measured["C3"]["flagged"])
        self.assertLess(measured["C3"]["residual_ratio"], 12)
        self.assertIn("C3", prepared.channels)
        self.assertGreater(measured["C4"]["residual_ratio"], 12)
        self.assertNotIn("C4", prepared.channels)
        reasons = {item["channel"]: item["reason"] for item in audit["channel_actions"]}
        self.assertIn("残余工频", reasons["C4"])
        self.assertIn("平直", reasons["F3"])

        unfiltered, flags = preprocess(raw, QCConfig(notch_hz=None))
        self.assertFalse(flags["line_noise"]["notch_applied"])
        self.assertIn("C4", unfiltered.channels)
        self.assertIsNone(
            next(
                item
                for item in flags["line_noise"]["channels"]
                if item["channel"] == "C4"
            )["residual_ratio"]
        )

        artifact = self.root / "waveform-test.npz"
        write_waveforms(artifact, raw, prepared)
        view = read_waveforms(artifact, "C3", 2, 10)
        self.assertEqual(len(view["time_s"]), len(view["processed"]))
        self.assertLessEqual(len(view["time_s"]), 850)
        self.assertGreater(
            max(upper for _, upper in view["raw"]),
            max(upper for _, upper in view["processed"]),
        )
        removed = read_waveforms(artifact, "C4", 2, 10)
        self.assertTrue(removed["raw"])
        self.assertIsNone(removed["processed"])
        np.testing.assert_array_equal(raw.data_uv, original)

    def test_guarded_features_with_stft_morlet_and_connectivity(self):
        config = ProtocolConfig(
            mode="event_locked", alignment="stimulus_onset", baseline_window=(-0.5, 0)
        )
        prepared, audit = preprocess(self.first, QCConfig())
        retained, _ = audit_epochs(
            prepared, epoch_recording(self.first, config), QCConfig(), audit
        )
        pipeline = PipelineConfig()
        erp = compute_erp(prepared, retained, config, pipeline.erp.model_copy(update={"channels": ["C3", "C4"]}))
        traces, spatial = erp["charts"][:2]
        expected = np.sqrt(np.mean(np.square([s["values"] for s in traces["series"]]), axis=0))
        np.testing.assert_allclose(spatial["series"][0]["values"], expected)
        self.assertEqual(spatial["x"], traces["x"])
        self.assertTrue(any(row["metric"] == "peak_latency_ms" for row in erp["rows"]))
        for method in ("stft", "morlet"):
            tf = compute_timefreq_erd_ers(
                prepared,
                retained,
                config,
                TimeFrequencyConfig(
                    method=method, channels=["C3", "C4"], bands=["Alpha", "Beta"]
                ),
            )
            self.assertTrue(tf["charts"][0]["kind"] == "heatmap")
            self.assertTrue(all(np.isfinite(row["value"]) for row in tf["rows"]))
        with self.assertRaises(ClinicalError):
            compute_erp(
                prepared, retained, ProtocolConfig(mode="resting"), pipeline.erp
            )
        rest = epoch_recording(self.first, ProtocolConfig()).segments
        for method in ("coherence", "plv", "wpli"):
            connection = compute_connectivity(
                prepared, rest, ProtocolConfig(), ConnectivityConfig(method=method)
            )
            self.assertTrue(all(0 <= row["value"] <= 1 for row in connection["rows"]))

    def test_all_statistics_designs_on_subject_level_and_no_false_pairs(self):
        subjects = [
            {"subject_id": f"T{i}", "group": "a" if i < 3 else "b"} for i in range(6)
        ]
        rows = []
        for i, record in enumerate(subjects):
            for j, level in enumerate(("pre", "post")):
                for repeat in range(5):
                    rows.append(
                        {
                            **record,
                            "session_id": level,
                            "condition": "X" if j == 0 else "Y",
                            "feature": "compute_psd",
                            "metric": "relative_power",
                            "band": "Alpha",
                            "channel": "C3",
                            "unit": "ratio",
                            "value": 0.1 * i + 0.02 * j * (i + 1),
                            "recording_id": f"{i}-{j}-{repeat}",
                            "protocol_mode": "sliding",
                            "reference": "合成参考",
                            "acq_date": ("2025-01-01", "2025-01-10")[j],
                        }
                    )
        for design, levels, count in (
            ("within_condition", ("X", "Y"), 6),
            ("paired_visit", ("pre", "post"), 6),
            ("between_group", ("a", "b"), 3),
        ):
            observations = rows if design == "within_condition" else [
                {**row, "condition": "同一采集条件"} for row in rows]
            result = clinical_statistics(
                observations,
                StatsConfig(design=design, levels=levels, channels=["C3"]),
                observations,
            )
            self.assertEqual(result["effective_counts"], dict.fromkeys(levels, count))
            self.assertIsNotNone(result["difference_ci95"])
            self.assertIsNotNone(result["effect_ci95"])
        one = clinical_statistics(
            [row for row in rows if row["session_id"] == "pre"],
            StatsConfig(design="paired_visit", levels=("pre", "post")),
            subjects,
        )
        self.assertEqual(one["effective_subjects"], 0)
        self.assertIsNone(one["p_value"])

    def test_coincident_event_aliases_do_not_inflate_erp(self):
        markers = tuple(EEGEvent(4, 0, label, "sidecar", "握拳") for label in ("A", "B", "C"))
        eeg = replace(self.first, events=markers)
        protocol = ProtocolConfig(mode="event_locked", event_labels=["A", "B", "C"], baseline_window=(-0.5, 0))
        plan = epoch_recording(eeg, protocol)
        self.assertEqual(len(plan.segments), 1)
        with self.assertRaisesRegex(ClinicalError, "不足 3"):
            compute_erp(eeg, plan.segments, protocol, PipelineConfig().erp)
        conflict = replace(eeg, events=(*markers[:2], replace(markers[2], condition="松手")))
        rejected = epoch_recording(conflict, protocol)
        self.assertFalse(rejected.segments)
        self.assertIn("不同实验条件", rejected.rejected[0]["reason"])

    def test_paired_statistics_requires_comparable_reference_condition_and_dates(self):
        records = [
            {"subject_id": "S01", "session_id": visit, "acq_date": day, "recording_id": visit,
             "reference": "CAR", "condition": "闭眼", "feature": "compute_psd", "metric": "relative_power",
             "band": "Alpha", "unit": "ratio", "channel": "C3", "value": value, "protocol_mode": "sliding"}
            for visit, day, value in (("pre", "2025-05-30", .15), ("post", "2025-06-19", .65))
        ]
        config = StatsConfig(design="paired_visit", levels=("pre", "post"), channels=["C3"])
        self.assertEqual(clinical_statistics(records, config, records)["effective_subjects"], 1)
        for changes in ({"reference": "双乳突"}, {"condition": "抓握"}, {"reference": "未标注（源记录）"},
                        {"acq_date": None}, {"acq_date": "2025-05-29"}):
            with self.subTest(changes=changes):
                modified = [records[0], {**records[1], **changes}]
                result = clinical_statistics(modified, config, modified)
                self.assertEqual(result["effective_subjects"], 0)
                self.assertIsNone(result["mean_difference"])
                self.assertTrue(result["excluded_subjects"])

    def test_fallback_trace_and_local_schema_api(self):
        local = self.root / "run-fallback"
        no_events = replace(self.records[0], event_roles={})
        with patch(
            "eeg_agent.clinical.pipeline.ingest_recording",
            return_value=replace(self.first, events=()),
        ):
            result = execute_pipeline(
                [no_events], "分析静息态 ERD恢复、频段功率", PipelineConfig(), local
            )
        case = result["records"][0]
        self.assertEqual(
            set(case["features"]),
            {"compute_psd", "compute_connectivity", "compute_lateralization"},
        )
        self.assertEqual(
            set(case["fallback"]["completed_alternatives"]),
            {"compute_connectivity", "compute_lateralization"},
        )
        self.assertIn("静息态", case["skipped"]["compute_timefreq_erd_ers"])
        self.assertTrue((local / "pipeline-config.json").is_file())
        webroot = self.root / "web"
        app = create_app(webroot, dataset_root=self.root / "demo")
        with app.test_client() as client:
            with client.get("/") as page:
                self.assertIn(b"/assets/clinical-chat.js", page.data)
            schemas = client.get("/api/clinical/contracts").get_json()
            self.assertEqual(set(schemas), set(TOOL_CONTRACTS))
            self.assertIn("properties", schemas["compute_connectivity"]["parameters"])
            record = client.get("/api/clinical/catalog").get_json()["records"][0]
            body = {
                "source": "real",
                "record_ids": [record["id"]],
                "config": {"protocol": {"mode": "sliding"}},
            }
            self.assertEqual(
                client.post("/api/clinical/runs", json=body).status_code, 403
            )
            response = client.post(
                "/api/clinical/runs", json=body, headers={"Origin": "http://localhost"}
            )
            self.assertEqual(response.status_code, 202)
            url = "/api/clinical/runs/" + response.get_json()["id"]
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                state = client.get(url).get_json()["state"]
                if state not in {"pending", "running"}:
                    break
                time.sleep(0.05)
            self.assertEqual(state, "complete")
            with client.get(url + "/files/results.json") as payload:
                self.assertIn(
                    "compute_psd", payload.get_json()["records"][0]["features"]
                )
            from io import BytesIO

            from docx import Document

            with client.get(url + "/files/report.docx") as report:
                self.assertEqual(report.status_code, 200)
                self.assertEqual(report.mimetype, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                word = Document(BytesIO(report.data))
                self.assertIn("待审核", word.paragraphs[1].text)
                self.assertTrue(word.tables)

    def test_pipeline_multiband_export_and_no_waveform_in_trace(self):
        folder = self.root / "paired-report"
        config = PipelineConfig(
            protocol=ProtocolConfig(
                mode="event_locked",
                alignment="stimulus_onset",
                baseline_window=(-0.5, 0),
            ),
            statistics=StatsConfig(
                design="paired_visit",
                levels=("pre", "post"),
                feature="compute_timefreq_erd_ers",
                channels=["C3", "C4"],
                extra_bands=["Beta"],
            ),
        )
        report = execute_pipeline(self.records, "", config, folder)
        self.assertEqual(report["statistics"]["effective_subjects"], 6)
        self.assertEqual(report["other_statistics"][0]["band"], "Beta")
        self.assertGreaterEqual(
            report["statistics"]["p_adjusted"], report["statistics"]["p_value"]
        )
        self.assertTrue((folder / "statistics.png").is_file())
        self.assertTrue((folder / "statistics-2.svg").is_file())
        trace = (folder / "trace.json").read_text(encoding="utf-8")
        self.assertNotIn("data_uv", trace)
        self.assertNotIn("waveform", trace)
        snapshot = json.loads(
            (folder / "pipeline-config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(snapshot["records"][0]["record_sha256"]), 64)
