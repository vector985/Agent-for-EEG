"""Grade local hospital browser evidence against the separately supplied scenario manifest."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from docx import Document

from eeg_agent.clinical.report_profiles import TITLES

RATIO_METRICS = {"plv", "wpli", "coherence", "relative_power", "bsi", "li"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def grade(case, row, folder):
    expected = case["expected"]
    checks = {}
    checks["browser"] = not row.get("failure")
    if case["mode"] == "no-run":
        if "blocker" in expected:
            blockers = (row.get("plan") or {}).get("blockers", [])
            checks["clarification"] = row.get("outcome") == "blocked" and any(
                b["field"] == expected["blocker"] for b in blockers)
        else:
            reply = " ".join([row.get("reply", ""), *(str(f["value"]) for f in row.get("facts", []))])
            checks["reply"] = row.get("outcome") == "no_plan" and bool(re.search(expected["reply"], reply))
        checks["no_execution"] = not row.get("runStarted") and not row.get("run") and not row.get("filename")
        return checks

    inventory = case["mode"] == "inventory"
    checks["outcome"] = row.get("outcome") == ("downloaded" if inventory else "completed")
    template = "inventory" if inventory else expected["template"]
    filename = row.get("filename") or ""
    checks["filename"] = Path(filename).name == filename and filename.endswith(".docx") and bool(
        re.match(expected.get("filename", re.escape(TITLES[template])), filename))
    if not checks["filename"]:
        return checks
    document = Document(folder / case["id"] / filename)
    checks["word_title"] = document.core_properties.title == TITLES[template]
    tables = [[c.text for c in r.cells] for t in document.tables for r in t.rows]
    if inventory:
        patients = case.get("patients")
        if patients:
            scope = next(t for t in document.tables if t.rows[0].cells[0].text == "患者编号")
            checks["word_scope"] = sorted(r.cells[0].text for r in scope.rows[1:]) == sorted(patients)
        return checks

    run = row["run"]
    checks["word_run_id"] = any(p.text.endswith(f"运行编号 {run['id']}") for p in document.paragraphs)
    records = run["records"]
    checks["scope"] = (len(records) == expected["records"] and
                       sorted({r["patient"] for r in records}) == sorted(expected["patients"]))
    if "dates" in expected:
        checks["dates"] = sorted({r["date"] for r in records}) == sorted(expected["dates"])
    if "hashes" in expected:
        checks["source_files"] = sorted(r["sha256"] for r in records) == sorted(expected["hashes"])
    checks["planned_tools"] = sorted(row["plan"]["tools"]) == sorted(expected["tools"])
    checks["executed_tools"] = all(
        not r.get("error") and r["filesRetained"] and
        set(r["tools"]).isdisjoint(r["skipped"]) and
        (set(r["tools"]) | set(r["skipped"])) == set(expected["tools"]) and
        all(isinstance(reason, str) and reason.strip() for reason in r["skipped"].values())
        for r in records)
    if not expected.get("insufficient_erp"):
        checks["requested_output"] = all(
            (all if expected.get("required_output_per_record") else any)(
                r.get("measures", {}).get(tool) for r in records) for tool in expected["tools"])
    measured = [m for r in records for measures in r.get("measures", {}).values() for m in measures]
    checks["numeric_domain"] = all(
        math.isfinite(m["value"]) and (
            m["metric"] not in RATIO_METRICS
            or (-1 if m["metric"] == "li" else 0) - 1e-9 <= m["value"] <= 1 + 1e-9)
        for m in measured)
    for key in ("connectivity", "lateralization"):
        if key in expected:
            checks[key] = row["plan"].get(key) == expected[key]
    if "matched" in expected:
        pairing = run["pairing"]
        checks["registered_pairs"] = pairing["matched_subjects"] == expected["matched"]
        reasons = pairing.get("reasons", [])
        if "scope_subjects" in pairing:
            checks["visit_exclusions_accounted_for"] = (
                len(set(reasons)) >= pairing["scope_subjects"] - pairing["matched_subjects"])
        if reasons:
            paragraphs = {paragraph.text for paragraph in document.paragraphs}
            checks["word_visit_exclusions"] = all(reason in paragraphs for reason in reasons)
    stats = run.get("stats")
    if case.get("task") and "matched" in expected:
        levels = defaultdict(set)
        for r in records:
            if expected.get("reference_guard") and (not r.get("reference") or r["reference"].startswith("未标注")):
                continue
            if r.get("validSegments", 0) < run["protocol"]["min_valid_trials"]:
                continue
            if any(m["metric"] == "relative_power" and m["band"] == "Alpha" and m["channel"] == "C3"
                   and math.isfinite(m["value"]) for m in r["measures"].get("compute_psd", [])):
                levels[r["patient"]].add((r.get("visit") or "").split("-")[0])
        pairs = sum({"baseline", "followup"} <= visits for visits in levels.values())
        checks["pairs_from_measurements"] = bool(stats and stats["pairs"] == stats["effective"] == pairs)
    if stats:
        checks["word_denominator"] = ["有效受试者", f"{stats['effective']} 人"] in tables
    if "effective" in expected:
        checks["effective_pairs"] = bool(stats and stats["effective"] == stats["pairs"] == expected["effective"])
    if expected.get("reference_guard"):
        checks["reference_guard"] = bool(stats and "参考方式" in stats["warning"]
                                         and any("参考方式" in item["reason"] for item in stats["exclusions"]))
    if case.get("qcScope"):
        checks["qc_rule"] = (run["qcConfig"]["artifact_scope"] == case["qcScope"]
                             and run["qcConfig"]["artifact_peak_to_peak_uv"] == 150)
    if "windows" in expected:
        checks["windows"] = [sum(r[field] for r in records) for field in ("validSegments", "segments")] == expected["windows"]
    if "required_metric" in expected:
        channel = "C3" if expected["required_metric"] == "relative_power" else "C3–C4"
        values = [m["value"] for r in records for name in expected["tools"] for m in r["measures"].get(name, [])
                  if m["metric"] == expected["required_metric"] and m["band"] == "Alpha" and m["channel"] == channel]
        checks["measurement"] = bool(values) and all(math.isfinite(v) for v in values)
        if "relative_alpha" in expected:
            checks["numeric_reference"] = len(values) == 1 and math.isclose(
                values[0], expected["relative_alpha"], rel_tol=1e-5, abs_tol=1e-8)
    if expected.get("insufficient_erp"):
        if case.get("task") and case.get("event"):
            checks["event_protocol"] = (
                run["protocol"]["event_labels"] == [case["event"]] and
                run["protocol"]["baseline_window"] == [-0.5, 0] and run["protocol"]["analysis_window"] == [0, 2])
        checks["erp_guard"] = run["status"] == "needs_review" and all(
            r["validSegments"] < run["protocol"]["min_valid_trials"] and
            bool(r["skipped"].get("compute_erp")) and "compute_erp" not in r["tools"] for r in records)
    return checks


def window_f1(case, row):
    """Positive class = excluded trial, with record identity part of the label."""
    gold = case["expected"]["excluded_trials"]
    records = row["run"]["records"]
    if sorted(r["sha256"] for r in records) != sorted(gold):
        return 0.0
    wanted = {(sha, trial) for sha, trials in gold.items() for trial in trials}
    found = set()
    for r in records:
        trials = r["excludedTrials"]
        if (len(trials) != r["segments"] - r["validSegments"] or len(set(trials)) != len(trials)
                or any(type(t) is not int or not 1 <= t <= r["segments"] for t in trials)):
            return 0.0
        found.update((r["sha256"], t) for t in trials)
    return 2 * len(wanted & found) / (len(wanted) + len(found)) if wanted or found else 1.0


def campaign(manifest, observed, digest):
    cases = [case for group in manifest["groups"] for case in group["cases"]]
    ids = [case["id"] for case in cases]
    if not ids or len(set(ids)) != len(ids) or observed.keys() - set(ids):
        raise ValueError("empty manifest, duplicate cases or unexpected evidence")
    output = []
    for case in cases:
        case_id = case["id"]
        row, folder = observed.get(case_id, ({}, None))
        checks, score, overlap = {}, 0.0, None
        error = None
        try:
            if not row:
                raise ValueError("missing evidence")
            if manifest.get("version") and row.get("manifestHash") != digest:
                raise ValueError("manifest hash mismatch")
            checks = grade(case, row, folder)
            if "excluded_trials" in case["expected"]:
                overlap = window_f1(case, row)
            # The clinical endpoint includes the requested report and valid
            # scope. Planning details are independently visible as audit checks.
            if manifest.get("version"):
                diagnostics = {"browser", "planned_tools"}
                if overlap is not None:
                    diagnostics.add("windows")
                outcome = [v for k, v in checks.items() if k not in diagnostics]
                score = float(bool(outcome) and all(outcome)) * (1.0 if overlap is None else overlap)
            else:
                score = float(all(checks.values()))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        failures = [name for name, passed in checks.items() if not passed]
        if overlap is not None and overlap != 1.0:
            failures.append("excluded_trial_identity")
        if error:
            failures.append(error)
        output.append({"id": case_id, "task": case.get("task", case["expected"].get("template", case["mode"])),
                       "horizon": case.get("horizon", "unspecified"), "score": score, "checks": checks,
                       "excluded_window_f1": overlap, "failures": failures, "elapsed_ms": row.get("elapsedMs"),
                       "conversation_usage": row.get("conversationUsage"), "stages": row.get("steps", []),
                       "routing": (row.get("plan") or {}).get("routing"),
                       "report_fields_source": (row.get("word") or {}).get("source"),
                       "trace_events": len(row["trace"]) if "trace" in row else None})
    def summary(key):
        groups = defaultdict(list)
        for item in output:
            groups[item[key]].append(item)
        return {name: {"n": len(rows), "passed": sum(not r["failures"] for r in rows),
                       "score": mean(r["score"] for r in rows)} for name, rows in groups.items()}
    tasks = summary("task")
    times = [r["elapsed_ms"] for r in output if r["elapsed_ms"] is not None]
    return {"version": manifest.get("version", "legacy"), "manifest_sha256": digest, "tasks": tasks,
            "horizons": summary("horizon"), "macro": mean(t["score"] for t in tasks.values()),
            "model_planning_requested": sum("model_plan" in r["stages"] for r in output),
            "model_plan_used": sum(r["routing"] == "provider_model_with_schema" for r in output),
            "median_case_ms": median(times) if times else None, "cases": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("evidence", nargs="+", type=Path, help="results.json files from one campaign")
    parser.add_argument("--output", type=Path, help="write aggregate scores and per-case checks to local JSON")
    args = parser.parse_args()
    observed = {}
    for path in args.evidence:
        for row in read(path):
            if row["id"] in observed:
                parser.error(f"duplicate evidence for {row['id']}")
            observed[row["id"]] = row, path.parent
    report = campaign(read(args.manifest), observed, hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    configs = []
    for path in args.evidence:
        metadata = path.with_name("campaign.json")
        if metadata.is_file():
            cfg = read(metadata)
            if cfg["manifestHash"] != report["manifest_sha256"]:
                parser.error("campaign metadata belongs to another manifest")
            configs.append({key: cfg[key] for key in ("enabled", "offline", "model")})
        else:
            configs.append(None)
    if any(cfg != configs[0] for cfg in configs):
        parser.error("inconsistent model configuration in supplied evidence")
    report["model_configuration"] = configs[0]
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for item in report["cases"]:
        print(item["id"], ", ".join(item["failures"]) or "PASS")
    for family, stats in report["tasks"].items():
        print(f"{family}: {stats['passed']}/{stats['n']} strict, score {stats['score']:.3f}")
    print(f"Macro task score: {report['macro']:.1%}")
    return int(any(item["failures"] for item in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
