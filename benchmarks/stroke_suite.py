"""Freeze the local stroke development scenarios and their reference window labels."""

import argparse
from copy import deepcopy
from datetime import date, timedelta
import json
import hashlib
from pathlib import Path

import mne
import numpy as np
from scipy import integrate, signal

from .stroke_review import read


TASKS = {
    "T1": ("资料与日期查询", ["UI-06", "UI-17", "UI-20"]),
    "T2": ("信号质控", ["UI-07", "QC-01", "QC-02", "QC-03", "QC-04"]),
    "T3": ("个体指标与事件分析", ["UI-01", "UI-14", "UI-15", "UI-21"]),
    "T4": ("同日多份与横向纳入", ["UI-02", "UI-04"]),
    "T5": ("跨日期纵向随访", ["UI-03", "UI-05", "UI-12", "UI-13", "UI-16", "UI-22"]),
    "T6": ("缺参追问与拒绝无依据的比较", ["UI-08", "UI-09", "UI-10", "UI-11", "UI-18", "UI-19"]),
}


def freeze(root):
    groups = [group for filename in ("browser-scenarios.json", "qc-browser-scenarios.json")
              for group in read(root / filename)["groups"]]
    dated = deepcopy(next(case for case in groups[0]["cases"] if case["id"] == "UI-03"))
    patient, = dated["expected"]["patients"]
    baseline, followup = sorted(date.fromisoformat(value) for value in dated["expected"]["dates"])
    # Start the requested interval after the baseline to exercise retrieving an earlier reference.
    start = baseline + timedelta(days=2)
    if start > followup:
        raise ValueError("The follow-up must occur at least two days after the baseline")
    dated.update(
        id="UI-22",
        prompt=f"回顾 {patient} 从 {start} 到 {followup} 的康复随访，对比 C3 的 Alpha 频段功率",
    )
    groups[0]["cases"].append(dated)
    reference = read(root / "browser-evidence/qc-window-diagnostics.json")
    hospital = root / "04-hospital-workspace"
    sources = read(hospital / "source_checks.json")["recordings"]
    erp_file = reference["UI-21"][0]["source_sha256"]
    psd_windows = next(r for r in reference["UI-05"] if r["source_sha256"] == erp_file)
    source = next(r for r in sources if r["sha256"] == erp_file)
    alpha = reference_alpha(hospital / source["path"], erp_file, psd_windows["windows"])
    assignments = {case: key for key, (_, cases) in TASKS.items() for case in cases}
    observed = []
    for group in groups:
        for case in group["cases"]:
            key = case["id"]
            observed.append(key)
            case["task"] = assignments[key]
            case["horizon"] = "long" if case["task"] in {"T4", "T5"} or case.get("event") or case.get("qcScope") else "short"
            expected = case["expected"]
            if key in {"UI-02", "UI-03", "UI-04", "UI-07", "UI-12", "UI-13", "UI-22"}:
                expected["hashes"] = sorted(r["sha256"] for r in sources
                                            if Path(r["path"]).parts[-3] in expected["patients"]
                                            and Path(r["path"]).parts[-2] in expected["dates"])
                if len(expected["hashes"]) != expected["records"]:
                    raise ValueError(f"Source register disagrees with {key}")
            if key == "UI-01":
                expected.update(hashes=[erp_file], relative_alpha=alpha)
            if key.startswith("QC-"):
                source = reference["UI-21" if case.get("event") else "UI-05"]
                rule = "old_pass" if case["qcScope"] == "all_eeg" else "target_and_spread_pass"
                expected["excluded_trials"] = {
                    row["source_sha256"]: [w["trial"] for w in row["windows"] if not w[rule]]
                    for row in source
                }
            if key in {"UI-01", "UI-14", "UI-15"}:
                expected["required_metric"] = {"UI-01": "relative_power", "UI-14": "plv", "UI-15": "li"}[key]
            if key == "UI-21":
                expected["insufficient_erp"] = True
            if key in {"UI-03", "UI-05", "UI-16", "UI-22", "QC-01", "QC-02"}:
                # These workspaces register visit roles and dates, but do not
                # register the hardware reference used by their source files.
                expected.update(reference_guard=True, effective=0)
            if key == "UI-04":
                expected["required_output_per_record"] = True
    if sorted(observed) != sorted(assignments):
        raise ValueError("Scenario IDs differ from the fixed stroke suite")
    return {"version": "stroke-dev-v3", "tasks": {k: v[0] for k, v in TASKS.items()}, "groups": groups}


def reference_alpha(path, digest, windows):
    """Independent fixed-reference calculation for the UI-01 acquisition."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError("Reference BDF checksum mismatch")
    with mne.io.read_raw_bdf(path, verbose="ERROR") as raw:
        fs = raw.info["sfreq"]
        pick = next(c for c in raw.ch_names if c.upper() == "C3")
        samples = raw.get_data(picks=[pick], units="uV")[0]
    filtered = signal.sosfiltfilt(signal.tf2sos(*signal.iirnotch(50, 30, fs)), samples)
    good = [filtered[round(w["start_s"] * fs):round(w["end_s"] * fs)]
            for w in windows if w["target_and_spread_pass"]]
    freq, power = signal.welch(np.stack(good), fs, nperseg=round(2 * fs))
    spectrum = power.mean(axis=0)
    def area(low, high):
        mask = (freq >= low) & (freq <= high)
        return integrate.trapezoid(spectrum[mask], x=freq[mask])
    return float(area(8, 13) / area(1, 45))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(freeze(args.local_root), ensure_ascii=False, indent=2), encoding="utf-8")
