import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document

from benchmarks.stroke_review import campaign, grade, window_f1
from eeg_agent.clinical.report_profiles import TITLES


class StrokeScoring(unittest.TestCase):
    def test_rejects_impossible_metric_missing_output_and_stale_word(self):
        tool = "compute_connectivity"
        template = "individual_record"
        title = TITLES[template]
        case = {"id": "T", "mode": "run", "expected": {"template": template, "records": 1,
                                                        "patients": ["H01"], "tools": [tool]}}
        record = {"patient": "H01", "filesRetained": True, "tools": [tool],
                  "skipped": {}, "measures": {tool: [{"metric": "plv", "value": .8}]}}
        row = {"outcome": "completed", "filename": title + ".docx", "plan": {"tools": [tool]},
               "run": {"id": "test-run", "records": [record]}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "T").mkdir()
            report = Document()
            report.core_properties.title = title
            paragraph = report.add_paragraph("运行编号 test-run")
            file = root / "T" / row["filename"]
            report.save(file)
            self.assertTrue(all(grade(case, row, root).values()))
            record["measures"][tool][0]["value"] = 88
            self.assertFalse(grade(case, row, root)["numeric_domain"])
            record.update(tools=[], skipped={tool: "无结果"}, measures={})
            self.assertFalse(grade(case, row, root)["requested_output"])
            paragraph.text = "运行编号 other-run"
            report.save(file)
            self.assertFalse(grade(case, row, root)["word_run_id"])

    def test_swapped_trials_and_records(self):
        case = {"expected": {"excluded_trials": {"a": [1, 3]}}}
        record = {"sha256": "a", "segments": 4, "validSegments": 2, "excludedTrials": [1, 2]}
        evidence = {"run": {"records": [record]}}
        self.assertEqual(window_f1(case, evidence), 0.5)
        record["sha256"] = "b"
        self.assertEqual(window_f1(case, evidence), 0)

    def test_macro_includes_missing_and_rejects_stale_evidence(self):
        cases = [{"id": str(i), "mode": "no-run", "task": task, "horizon": "short",
                  "expected": {"reply": "缺日期"}} for i, task in enumerate(["T1", "T1", "T2"])]
        manifest = {"version": "v2", "groups": [{"cases": cases}]}
        valid = {"manifestHash": "digest", "reply": "缺日期", "outcome": "no_plan"}
        observed = {"0": (valid, None), "1": ({**valid, "manifestHash": "old"}, None)}
        report = campaign(manifest, observed, "digest")
        self.assertEqual(report["macro"], 0.25)
        self.assertEqual(len(report["cases"]), 3)
        self.assertIn("manifest hash mismatch", str(report["cases"][1]["failures"]))
