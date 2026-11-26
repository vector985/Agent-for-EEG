"""Offline scoring using provenance, analytical powers and file read-back."""

from collections import defaultdict
from statistics import median

import numpy as np
from PIL import Image

from eeg_agent.science import TOOLS, EEGError, read_power
from eeg_agent.workflow import verify_completion

from .tasks import NAMES


def expected_power(task):
    plateau = task["fixture"]["amplitude"] * (1 + np.arange(len(NAMES)) / 4)
    reference = next(
        (step["arguments"] for step in task["recipe"] if step["tool"] == "rereference"),
        None,
    )
    if reference is not None:
        refs = reference["channels"] or NAMES
        plateau -= np.mean([plateau[NAMES.index(name)] for name in refs])
    expected = np.array(
        [plateau[NAMES.index(name)] ** 2 / 2 for name in task["selected"]]
    )
    if any(step["arguments"].get("relative") for step in task["recipe"]):
        expected[:] = 1
    return expected


def parameters(task, observed):
    key_fields = {
        "select": ("channels",),
        "notch": ("hz",),
        "welch": ("seconds", "overlap"),
        "stft": ("seconds", "overlap"),
        "bandpower": ("low", "high", "relative"),
        "crop": ("start", "stop"),
        "bandpass": ("low", "high", "order"),
        "rereference": ("channels",),
        "resample": ("hz",),
        "plot": ("kind", "channel"),
    }
    matched = defaultdict(int)
    good, total = 0, 0
    for item in task["recipe"]:
        tool = item["tool"]
        if tool not in key_fields:
            continue
        arguments = dict(item["arguments"])
        if TOOLS[tool][1]:
            arguments.setdefault("source", "fixture")
        expected = TOOLS[tool][0].model_validate(arguments).model_dump()
        choices = observed.get(tool, [])
        number = matched[tool]
        values = choices[number] if len(choices) > number else {}
        matched[tool] += 1
        for name in key_fields[tool]:
            total += 1
            good += name in values and values[name] == expected[name]
    return good, total


def _assert_outputs(task, run, targets):
    records = run.artifacts()
    verify_completion(run, targets)
    observed = [records[key] for key in targets]
    committed = defaultdict(list)
    for record in observed:
        committed[record["tool"]].append(record["parameters"])
    if parameters(task, committed)[0] != parameters(task, committed)[1]:
        return "scientific_parameters"
    for record in observed:
        path = run.path(record)
        kind = record["kind"]
        if kind in {"welch", "stft"}:
            with np.load(path / ("psd.npz" if kind == "welch" else "stft.npz")) as spec:
                f, density = spec["freq"], spec["density"]
                if not np.isfinite(density).all() or (density < 0).any():
                    return "nonfinite_spectrum"
                if kind == "stft":
                    density = density.mean(axis=-1)
                    if not np.all(np.diff(spec["time"]) > 0):
                        return "invalid_times"
                target = task["fixture"]["frequency"]
                in_band = (f >= target - 2) & (f <= target + 2)
                peaks = f[in_band][density[:, in_band].argmax(axis=1)]
                if np.any(abs(peaks - task["fixture"]["frequency"]) > f[1] + 1e-9):
                    return "peak_frequency"
        elif kind == "bandpower":
            rows = read_power(path)
            values = np.array([float(row["power"]) for row in rows])
            relative = next(
                step["arguments"].get("relative")
                for step in task["recipe"]
                if step["tool"] == "bandpower"
            )
            if [row["channel"] for row in rows] != task["selected"] or any(
                row["unit"] != ("fraction" if relative else "µV²") for row in rows
            ):
                return "power_rows"
            if not np.allclose(
                values, expected_power(task), rtol=task["numeric_rtol"], atol=0.015
            ):
                return "power_tolerance"
        elif kind == "figure":
            with Image.open(next(path.glob("*.png"))) as image:
                image.verify()
            parent = records[record["parent"]]
            if record["metadata"]["kind"] == "bar" and parent["kind"] != "bandpower":
                return "figure_lineage"
    return None


def score(task, run, outcome, elapsed):
    events = run.events()
    first, final = defaultdict(list), defaultdict(list)
    for event in events:
        if (
            event["event"] in {"attempt", "error"}
            and not first[event["tool"]]
            and isinstance(event["arguments"], dict)
        ):
            first[event["tool"]].append(event["arguments"])
        if event["event"] == "commit":
            final[event["tool"]].append(event["arguments"])
    before = parameters(task, first)
    after = parameters(task, final)
    usage = defaultdict(int)
    for event in events:
        if event["event"] == "model_response":
            for key, value in event["usage"].items():
                usage[key] += value
    state = outcome["status"]
    error = (outcome.get("error") or {}).get("code")
    expected = task["expected_error"]
    if expected:
        valid = (
            state in {"failed", "clarification"}
            and error == expected
            and any(
                event["event"] == "error" and event["error"]["code"] == expected
                for event in events
            )
        )
        issue = None if valid else "incorrect_termination"
    elif state != "success":
        issue = error or state
    else:
        try:
            issue = _assert_outputs(task, run, outcome["artifacts"])
        except (
            EEGError,
            OSError,
            ValueError,
            KeyError,
            IndexError,
            StopIteration,
        ) as exc:
            issue = "unverifiable_" + type(exc).__name__
    return {
        "task": task["id"],
        "tier": task["tier"],
        "category": task["category"],
        "fault": task["fault"],
        "passed": issue is None,
        "state": state,
        "error": error,
        "issue": issue,
        "fault_triggered": any(event["event"] == "fault" for event in events),
        "parameters_first": before,
        "parameters_after": after,
        "seconds": round(elapsed, 4),
        "model_requests": sum(event["event"] == "model_request" for event in events),
        "usage": dict(usage),
    }


def summarize(rows):
    solve = [row for row in rows if row["category"] != "termination"]
    stop = [row for row in rows if row["category"] == "termination"]
    faults = [row for row in rows if row["category"] == "fault"]
    triggered = [row for row in faults if row["fault_triggered"]]
    reported = [row for row in rows if row["state"] == "success"]
    seconds = [row["seconds"] for row in rows]

    def rate(values):
        return [sum(row["passed"] for row in values), len(values)]

    return {
        "success": rate(solve),
        "correct_termination": rate(stop),
        "recovered": rate(triggered),
        "fault_coverage": [len(triggered), len(faults)],
        "scheduled_fault_pass": rate(faults),
        "silent_errors": [sum(not row["passed"] for row in reported), len(reported)],
        "parameters_first": [
            sum(row["parameters_first"][i] for row in rows) for i in (0, 1)
        ],
        "parameters_after": [
            sum(row["parameters_after"][i] for row in rows) for i in (0, 1)
        ],
        "median_seconds": round(median(seconds), 4) if seconds else None,
        "p95_seconds": round(float(np.quantile(seconds, 0.95)), 4) if seconds else None,
        "model_requests": sum(row["model_requests"] for row in rows),
        "usage": {
            key: sum(row["usage"].get(key, 0) for row in rows)
            for key in {key for row in rows for key in row["usage"]}
        },
        "cost": round(sum(row["cost"] for row in rows), 8)
        if rows and all(row.get("cost") is not None for row in rows)
        else None,
        "cost_per_success": (
            round(
                sum(row["cost"] for row in rows) / sum(row["passed"] for row in solve),
                8,
            )
            if any(row["passed"] for row in solve)
            and all(row.get("cost") is not None for row in rows)
            else None
        ),
    }
