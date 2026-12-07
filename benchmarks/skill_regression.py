"""Replay local skill cases and compare outcomes with a preserved run."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from eeg_agent.clinical.skills import SKILLS, skill_snapshot


def load_cases(folder):
    dialogue = []
    for line in (folder / "dialogue.log").read_text(encoding="utf-8-sig").splitlines():
        if line.startswith(("PASS | ", "FAIL ")):
            verdict, name, _ = line.rsplit(" | ", 2)
            dialogue.append({
                "id": f"dialogue:{name}",
                "status": "PASS" if verdict == "PASS" else "FAIL",
                "detail": verdict,
            })
    clinical = json.loads((folder / "clinical" / "benchmark-results.json").read_text(encoding="utf-8"))
    rows = dialogue + [{**row, "id": f"clinical:{row['id']}"} for row in clinical["cases"]]
    cases = {row["id"]: row for row in rows}
    if not dialogue or not clinical["cases"] or len(cases) != len(rows):
        raise ValueError(f"Missing or duplicate regression cases in {folder}")
    return cases


def run_suite(module, log, args=()):
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            [sys.executable, "-m", module, *args],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            check=False,
        )
    if completed.returncode not in {0, 1}:
        raise RuntimeError(f"{module} did not complete. See {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-dir", type=Path, default=Path("F:/EEG/Public Data"))
    parser.add_argument("--baseline", type=Path, help="Previous dialogue.log and clinical benchmark directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(args.public_dir.resolve()):
        parser.error("Choose an output outside the original EEG dataset.")
    if output.exists():
        parser.error("Choose a fresh output directory to preserve the previous evidence.")
    previous = load_cases(args.baseline) if args.baseline else {}
    output.mkdir(parents=True)
    run_suite("benchmarks.dialogue", output / "dialogue.log")
    run_suite("benchmarks.clinical_datasets", output / "clinical.log", (
        "--public-dir", str(args.public_dir), "--output", str(output / "clinical"),
    ))
    current = load_cases(output)
    missing = sorted(previous.keys() - current.keys())
    regressed = sorted(
        key for key in previous.keys() & current.keys()
        if previous[key]["status"] == "PASS" and current[key]["status"] != "PASS"
    )
    changed = [
        {"id": key, "before": previous[key]["status"], "after": current[key]["status"]}
        for key in sorted(previous.keys() & current.keys())
        if previous[key]["status"] != current[key]["status"]
    ]
    skills = [skill_snapshot(name) for name in SKILLS]
    prior_manifest = args.baseline / "regression.json" if args.baseline else None
    prior_skills = {}
    if prior_manifest and prior_manifest.is_file():
        prior_skills = {
            row["id"]: row
            for row in json.loads(prior_manifest.read_text(encoding="utf-8"))["skills"]
        }
    unversioned_changes = [
        row["id"] for row in skills
        if row["id"] in prior_skills
        and row["version"] == prior_skills[row["id"]]["version"]
        and row["digest"] != prior_skills[row["id"]]["digest"]
    ]
    totals = dict(sorted(Counter(row["status"] for row in current.values()).items()))
    summary = {
        "skills": skills,
        "unversioned_changes": unversioned_changes,
        "baseline": str(args.baseline) if args.baseline else None,
        "totals": totals,
        "changed": changed,
        "regressions": regressed,
        "missing": missing,
        "cases": list(current.values()),
    }
    (output / "regression.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"{totals}; {len(regressed)} regressions, {len(missing)} missing cases, "
          f"{len(unversioned_changes)} changes without a version bump. {output}")
    return int(bool(regressed or missing or unversioned_changes or totals.get("FAIL")))


if __name__ == "__main__":
    raise SystemExit(main())
