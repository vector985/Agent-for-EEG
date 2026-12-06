from datetime import date
from pathlib import Path
from unittest import TestCase

from docx import Document

from eeg_agent.clinical.contracts import ClinicalError
from eeg_agent.clinical.followup import select_followup
from eeg_agent.clinical.ingest import CatalogRecord
from eeg_agent.clinical.planning import acquisition_dates, scope
from eeg_agent.clinical.report_profiles import report_candidates
from eeg_agent.clinical.word_report import clinical_review, render_word_report


def row(subject, day, group=None):
    return {"subject_id": subject, "acq_date": day, "group": group}


class ReportProfiles(TestCase):
    def test_word_keeps_reasons_for_patients_excluded_before_signal_analysis(self):
        reason = "H02 缺少已登记的随访记录。"
        result = {
            "config": {"generated_at": "2026-12-06", "conversation": {"purpose": "followup"}},
            "record_dates": {"a": "2025-05-30", "b": "2025-06-19"},
            "records": [
                {"id": "a", "subject_id": "H01", "session_id": "pre", "features": {}},
                {"id": "b", "subject_id": "H01", "session_id": "post", "features": {}},
            ],
            "pairing": {"scope_subjects": 2, "matched_subjects": 1, "reasons": [reason]},
        }
        paragraphs = [p.text for p in Document(render_word_report(result, "test-run")).paragraphs]
        self.assertIn(reason, paragraphs)
        self.assertTrue(any("1 位具备访视对照" in text for text in paragraphs))

    def test_review_explains_insufficient_erp_and_keeps_pairing_scope(self):
        result = {"records": [{"qc": {"raw_trials": 4, "retained_trials": 2},
                               "skipped": {"compute_erp": "有效试次不足 3"}}],
                  "pairing": {"scope_subjects": 2, "matched_subjects": 1}}
        summary = clinical_review(result, "individual_longitudinal")
        for fact in ("2/4", "有效试次不足 3", "1 位具备访视对照"):
            self.assertIn(fact, summary)

    def test_verified_dates_determine_scope(self):
        day, later = "2026-03-01", "2026-03-10"
        self.assertEqual(report_candidates([row("H01", None)], {}), ["individual_record"])
        self.assertEqual(report_candidates([row("H01", day)] * 2, {}), ["individual_day"])
        self.assertEqual(report_candidates([row("H01", day), row("H01", later)], {}), ["individual_longitudinal"])
        self.assertEqual(report_candidates([row("H01", day), row("H02", day)], {}), ["cohort_day"])
        self.assertEqual(report_candidates([row("H01", day), row("H02", later)], {}), ["coverage"])
        self.assertEqual(report_candidates([row("H01", day), row("H02", None)], {}), ["coverage"])
        self.assertEqual(
            report_candidates([row(s, d) for s in ("H01", "H02") for d in (day, later)], {}),
            ["cohort_longitudinal"],
        )

    def test_longitudinal_word_does_not_infer_trend_from_undocumented_reference(self):
        tool = "compute_psd"
        records = [
            {"id": str(i), "subject_id": "H01", "snapshot": {"applied_reference": "未标注（源记录）"},
             "features": {tool: {"rows": [
                 {"metric": "relative_power", "value": value, "condition": "静息", "band": "Alpha",
                  "channel": "C3", "unit": "ratio"}], "protocol_mode": "sliding"}}}
            for i, value in enumerate((.15, .65))
        ]
        result = {"config": {"resolved_pipeline": {"features": [tool]}}, "records": records,
                  "record_dates": {"0": "2025-05-30", "1": "2025-06-19"}}
        text = clinical_review(result, "individual_longitudinal")
        self.assertIn("不足以核对跨记录可比性", text)
        self.assertNotIn("变为", text)

    def test_group_profile_needs_both_registered_groups(self):
        stats = {"statistics": {"design": "between_group", "levels": ["A", "B"]}}
        day = date(2026, 3, 1).isoformat()
        self.assertEqual(report_candidates([row("H01", day, "A"), row("H02", day)], stats), ["cohort_day"])
        self.assertEqual(report_candidates([row("H01", day, "A"), row("H02", day, "B")], stats),
                         ["cohort_group", "cohort_day"])

    def test_date_scope_keeps_same_day_repeats_and_distinguishes_ranges(self):
        dates = ["2026-03-01", "2026-03-01", "2026-03-05", "2026-03-10"]
        records = [CatalogRecord(str(i), Path(f"{i}.bdf"), "H01", "visit", acq_date=day)
                   for i, day in enumerate(dates)]
        self.assertEqual(len(scope(records, [], "统计 H01 2026年3月1日 记录")), 2)
        self.assertEqual(len(scope(records, [], "统计 H01 2026-03-01 到 2026-03-10 记录")), 4)
        self.assertEqual(len(scope(records, [], "统计 H01 2026-03-01 和 2026-03-10 记录")), 3)
        with self.assertRaises(ClinicalError):
            acquisition_dates("统计 2026-02-30 的记录")

    def test_followup_keeps_repeated_files_without_inflating_subject_count(self):
        records = [
            CatalogRecord(f"{subject}-{stage}-{index}", Path(f"{index}.bdf"), subject,
                          f"{stage}-{day}", acq_date=day, visit_role=stage)
            for subject, days in {"H01": ("2025-01-01", "2025-01-20"),
                                  "H02": ("2025-01-02", "2025-01-21")}.items()
            for stage, day in zip(("baseline", "followup"), days)
            for index in range(2)
        ]
        selection = select_followup(records, "历史康复随访", today=date(2026, 12, 6))
        self.assertEqual(selection.levels, ("baseline", "followup"))
        self.assertEqual(selection.matched_subjects, 2)
        self.assertEqual(len(selection.records), 8)
        self.assertEqual(set(selection.level_by_record.values()), {"baseline", "followup"})
        self.assertFalse(select_followup(records, "相比入院", today=date(2026, 12, 6)).records)

    def test_followup_rejects_undated_or_future_and_accepts_explicit_range(self):
        now = date(2026, 12, 6)
        def visits(base_date, follow_date):
            return [
                CatalogRecord("a", Path("base.bdf"), "H01", "admission", acq_date=base_date, visit_role="admission"),
                CatalogRecord("b", Path("follow.bdf"), "H01", "followup", acq_date=follow_date, visit_role="followup"),
            ]
        for baseline, followup in ((None, None), ("2025-05-30", None), ("2026-12-07", "2026-12-08"),
                                   ("2025-06-19", "2025-05-30")):
            with self.subTest(baseline=baseline, followup=followup):
                selection = select_followup(visits(baseline, followup), "相比入院康复随访", today=now)
                self.assertEqual(selection.matched_subjects, 0)
                self.assertTrue(selection.reasons)
        records = visits("2025-05-30", "2025-06-19")
        selection = select_followup(records, "相比入院，回顾 2025-06-01 到 2025-06-19 的康复随访", today=now)
        self.assertEqual(selection.records, records)
        self.assertEqual(selection.matched_subjects, 1)
