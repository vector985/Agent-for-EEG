"""Reference recipes and shared checks for completed workflows."""

from .science import TOOLS, EEGError


def step(name, tool, source=None, **arguments):
    if source:
        arguments["source"] = f"@{source}"
    return {"id": name, "tool": tool, "arguments": arguments}


def reference(
    notch_hz=50.0, low=8.0, high=13.0, channels=None, window=2.0, montage=None
):
    recipe = [
        step("raw", "import_recording", montage=montage),
        step("inspection", "inspect_recording", "raw"),
    ]
    raw = "raw"
    if channels:
        recipe.append(step("selected", "select", raw, channels=channels))
        raw = "selected"
    if notch_hz is not None:
        recipe.append(step("filtered", "notch", raw, hz=notch_hz))
        raw = "filtered"
    return recipe + [
        step("psd", "welch", raw, seconds=window),
        step("power", "bandpower", "psd", low=low, high=high),
        step("figure", "plot", "power", kind="bar"),
    ]


def erp_reference(conditions, tmin, tmax, baseline, channel):
    recipe = [step("raw", "import_recording")]
    source = "raw"
    if channel:
        recipe.append(step("selected", "select", source, channels=[channel]))
        source = "selected"
    return recipe + [
        step(
            "epochs",
            "epoch",
            source,
            annotations=conditions,
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
        ),
        step("average", "erp", "epochs", conditions=conditions),
        step("figure", "plot", "average", kind="erp_waveform", channel=channel),
    ]


def resolve(step, mapped):
    arguments = dict(step["arguments"])
    source = arguments.get("source")
    if isinstance(source, str) and source.startswith("@"):
        if source[1:] not in mapped:
            raise EEGError(
                "invalid_plan", "Plan contains an unavailable upstream step", "source"
            )
        arguments["source"] = mapped[source[1:]]
    return arguments


def check_plan(recipe):
    ids = set()
    if not isinstance(recipe, list) or not 1 <= len(recipe) <= 24:
        raise EEGError("invalid_plan", "Expected between one and 24 plan steps")
    for item in recipe:
        if not isinstance(item, dict) or set(item) != {"id", "tool", "arguments"}:
            raise EEGError(
                "invalid_plan", "Each plan step needs id, tool and arguments"
            )
        name, tool, arguments = item["id"], item["tool"], item["arguments"]
        if (
            not isinstance(name, str)
            or not name
            or name in ids
            or not isinstance(tool, str)
            or tool not in TOOLS
            or not isinstance(arguments, dict)
        ):
            raise EEGError(
                "invalid_plan", "Step IDs must be unique, and tools must be registered"
            )
        if TOOLS[tool][1]:
            source = arguments.get("source")
            if (
                not isinstance(source, str)
                or not source.startswith("@")
                or source[1:] not in ids
            ):
                raise EEGError(
                    "invalid_plan",
                    "Plan sources must refer to an earlier step with @id",
                )
        ids.add(name)
    return recipe


def verify_completion(run, produced):
    records = run.artifacts()
    observed = [records[key] for key in dict.fromkeys(produced) if key in records]
    constraints = run.config.get("constraints", {})
    if not observed or not all(run.verified(record, records) for record in observed):
        raise EEGError("incomplete", "Run cannot finish without verified artifacts")
    required = constraints.get("outputs", [])
    for output in required:
        if not any(
            record["kind"] == output or record["metadata"].get("kind") == output
            for record in observed
        ):
            raise EEGError(
                "incomplete", "Requested output is missing", "outputs", required
            )
    terminal = [
        record
        for record in observed
        if record["kind"] in {"welch", "stft", "bandpower", "epochs", "erp", "figure"}
        and not any(other["parent"] == record["id"] for other in observed)
    ]
    for end in terminal:
        ancestry = set()
        current = end
        while current:
            ancestry.add(current["tool"])
            current = records.get(current["parent"])
        if not set(constraints.get("required_processing", [])).issubset(ancestry):
            raise EEGError(
                "incomplete",
                "Required preprocessing is absent from an output's inputs",
                "required_processing",
                constraints["required_processing"],
            )


def restore_artifacts(run, produced):
    records = run.artifacts()
    restored = {}

    def visit(key):
        if key in restored:
            return restored[key]
        if key not in records:
            raise EEGError(
                "corrupt_artifact", "A checkpoint references a missing artifact"
            )
        record = records[key]
        if run.verified(record, records):
            restored[key] = key
            return key
        arguments = dict(record["parameters"])
        if record["parent"]:
            arguments["source"] = visit(record["parent"])
        response = run.call(
            record["tool"], arguments, validate=record["validated"], recover=True
        )
        if response["status"] != "ok":
            raise EEGError(
                "corrupt_artifact", "A damaged checkpoint could not be reconstructed"
            )
        replacement = response["artifact_ids"][0]
        run.event("restore_artifact", previous=key, artifact=replacement)
        restored[key] = replacement
        return replacement

    return [visit(key) for key in produced]


def execute_recipe(run, recipe, *, validate=True, recover=True, retries=2):
    mapped = {}
    for item in recipe:
        parameters = resolve(item, mapped)
        for attempt in range(retries + 1):
            response = run.call(
                item["tool"], parameters, validate=validate, recover=recover
            )
            if response["status"] == "ok":
                mapped[item["id"]] = response["artifact_ids"][0]
                break
            if attempt == retries or response["error"]["code"] not in {
                "transient_io",
                "invalid_output",
            }:
                return run.finish("failed", response["error"], list(mapped.values()))
            if response["error"]["code"] == "transient_io":
                from time import sleep

                sleep(0.1 * 2**attempt)
            run.event(
                "retry",
                tool=item["tool"],
                reason=response["error"]["code"],
                attempt=attempt + 1,
            )
    try:
        if validate:
            verify_completion(run, list(mapped.values()))
    except EEGError as exc:
        return run.finish("failed", exc.info, list(mapped.values()))
    return run.finish("success", targets=list(mapped.values()))
