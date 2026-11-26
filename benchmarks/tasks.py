"""Versioned task families with independent analytical expectations."""

from eeg_agent.workflow import step

REVISION = "synthetic-v1"
NAMES = ("Fp1", "Fp2", "Cz", "Oz")


def build_task(tier, index, split):
    dev = split == "dev"
    failure = None
    fault = None
    n = index if dev else index % 12
    window = (2.0, 2.5, 3.0)[n % 3]
    fs = (256, 256, 512)[n % 3]
    frequency = (10, 12, 14)[n % 3]
    amplitude = 12 + n if dev else 17 + index
    low, high = frequency - 2.0, frequency + 2.0
    if not dev and index >= 16 and tier == "short":
        fs = 80 if index == 16 else 100
        failure = "nyquist"
    if not dev and index >= 16 and tier == "medium":
        failure = "missing_channel"
    if not dev and index >= 16 and tier == "long":
        failure = "invalid_positions"
    outputs = []
    recipe = [step("raw", "import_recording")]
    words = ["Import and inspect the selected EEG recording."]
    if not dev:
        recipe.append(step("inspect", "inspect_recording", "raw"))
    else:
        words = ["Import the selected EEG recording."]
    raw = "raw"
    selected = list(NAMES)
    if dev and tier == "short":
        win_source, plot_kind = "stft", "time_frequency"
        recipe += [
            step("tf", win_source, raw, seconds=window),
            step("figure", "plot", "tf", kind=plot_kind, channel="Cz"),
        ]
        words += [
            f"Compute a Hann STFT with {window:g} second windows and 50% overlap. Plot the Cz spectrogram."
        ]
        outputs += [win_source, plot_kind]
    elif failure == "nyquist":
        recipe += [
            step("clean", "notch", raw, hz=50.0),
            step("psd", "welch", "clean", seconds=window),
        ]
        words += [
            "Apply a 50 Hz notch, then estimate Welch PSD. Preserve the specified notch frequency."
        ]
        outputs += ["welch"]
    else:
        if tier == "medium":
            selected = ["Fp2", "Cz"] if n % 2 == 0 else ["Oz", "Fp1"]
            if failure:
                selected = ["Cz", "Pz"] if index == 16 else ["Oz", "T9"]
            recipe += [step("selected", "select", raw, channels=selected)]
            words += ["Select these channels in order: " + ", ".join(selected) + "."]
            raw = "selected"
            if not dev:
                recipe += [step("clean", "notch", raw, hz=50.0)]
                words += ["Apply a 50 Hz notch."]
                raw = "clean"
        if tier == "long":
            start, stop = (2.0, 18.0) if n % 2 else (1.0, 17.0)
            recipe += [step("crop", "crop", raw, start=start, stop=stop)]
            words += [f"Crop to [{start:g}, {stop:g}) seconds."]
            raw = "crop"
            if dev:
                recipe += [
                    step("clean", "notch", raw, hz=50.0),
                    step("rate", "resample", "clean", hz=128.0),
                ]
                words += ["Apply a 50 Hz notch then resample to 128 Hz."]
                raw = "rate"
                recipe += [
                    step("tf", "stft", raw, seconds=window),
                    step("tfplot", "plot", "tf", kind="time_frequency", channel="Cz"),
                ]
                words += [
                    f"Compute {window:g} second STFT and plot the Cz spectrogram."
                ]
                outputs += ["stft", "time_frequency"]
            else:
                refs = ["Cz"] if n % 2 else None
                recipe += [step("rep", "rereference", raw, channels=refs)]
                words += [
                    "Use Cz as the EEG reference."
                    if refs
                    else "Use an average EEG reference."
                ]
                selected = ["Fp1", "Fp2", "Oz"]
                recipe += [step("selected", "select", "rep", channels=selected)]
                words += ["Keep Fp1, Fp2 and Oz in that order."]
                recipe += [
                    step("clean", "bandpass", "selected", low=4.0, high=35.0),
                    step("rate", "resample", "clean", hz=128.0),
                ]
                words += [
                    "Apply a 4–35 Hz zero-phase Butterworth bandpass of order 4, then resample to 128 Hz."
                ]
                raw = "rate"
        recipe += [step("psd", "welch", raw, seconds=window)]
        words += [f"Use Welch with {window:g} second Hann windows and 50% overlap."]
        relative = [5.0, 32.0] if dev and tier == "medium" else None
        recipe += [
            step("power", "bandpower", "psd", low=low, high=high, relative=relative)
        ]
        words += [
            f"Export per-channel {'relative' if relative else 'absolute'} {low:g}–{high:g} Hz band power as CSV."
        ]
        if relative:
            words += ["Use 5–32 Hz total power as the denominator."]
        outputs += ["bandpower"]
        if tier in {"medium", "long"} and not dev or tier == "long":
            plot_kind = (
                "topography"
                if failure == "invalid_positions"
                else ("spectrum" if dev else "bar")
            )
            recipe += [
                step(
                    "figure",
                    "plot",
                    "psd" if plot_kind == "spectrum" else "power",
                    kind=plot_kind,
                )
            ]
            words += [f"Save the {plot_kind} plot as a PNG."]
            if failure == "invalid_positions":
                words += [
                    "Use only the provided electrode positions; no montage is specified."
                ]
            outputs += [plot_kind]
    if not dev and 12 <= index < 16:
        slot = index - 12
        effect = ("transient", "nan", "interruption", "interruption")[slot]
        tool = "welch" if slot < 3 else "bandpower"
        point = ("before", "after_write", "after_publish", "after_commit")[slot]
        fault = {"tool": tool, "point": point, "effect": effect}
    if dev and index == 3:
        fault = {
            "tool": "stft" if tier == "short" else "welch",
            "point": "before",
            "effect": "transient",
        }
    hard = [
        item["tool"]
        for item in recipe
        if item["tool"]
        in {"crop", "select", "notch", "bandpass", "rereference", "resample"}
    ]
    return {
        "id": f"{split}-{tier}-{index + 1:02d}",
        "split": split,
        "tier": tier,
        "revision": REVISION,
        "category": "termination" if failure else ("fault" if fault else "normal"),
        "instruction": " ".join(words),
        "recipe": recipe,
        "expected_error": failure,
        "fault": fault,
        "constraints": {"outputs": outputs, "required_processing": hard},
        "fixture": {"sfreq": fs, "amplitude": amplitude, "frequency": frequency},
        "selected": selected,
        "numeric_rtol": 0.07 if tier == "long" else 0.05,
    }


def all_tasks():
    return [
        build_task(tier, i, split)
        for split, count in [("dev", 4), ("holdout", 18)]
        for tier in ("short", "medium", "long")
        for i in range(count)
    ]
