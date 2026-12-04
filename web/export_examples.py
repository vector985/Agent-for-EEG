"""Build public workbench examples from the existing local workflows."""

import argparse
import re
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from benchmarks.run import Replay
from benchmarks.tasks import all_tasks
from eeg_agent.cli import execute, make_config
from eeg_agent.engine import Run, encode
from eeg_agent.fixtures import make_bdf
from eeg_agent.model import PROVIDERS, Chat
from eeg_agent.web import Options, run_summary, visualization


def export_run(run, output):
    output.mkdir(parents=True, exist_ok=True)
    view = visualization(run)
    index = run.artifacts()
    links = {}
    for artifact in view["files"]:
        record = index[artifact["artifact"]]
        name = artifact["name"]
        published = f"{artifact['artifact'][:12]}-{name}"
        copyfile(run.path(record) / name, output / published)
        links[f"{record['path']}/{name}"] = published
        artifact["url"] = published

    report = (run.directory / "report.md").read_text(encoding="utf-8")
    report = re.sub(
        r"\[([^\]]+)\]\((artifacts/[^)]+)\)",
        lambda match: (
            f"[{match[1]}]({links[match[2]]})" if match[2] in links else f"`{match[1]}`"
        ),
        report,
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    copyfile(run.directory / "events.jsonl", output / "events.jsonl")
    (output / "data.json").write_text(
        encode({"run": run_summary(run), "result": view}), encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "providers.json").write_text(
        encode({
            name: {"url": f"{url}/chat/completions", "model": model}
            for name, (url, model, _) in PROVIDERS.items()
        }),
        encoding="utf-8",
    )
    with TemporaryDirectory(prefix="agent4eeg-examples-") as directory:
        root = Path(directory)
        source = make_bdf(root / "alpha256.bdf")
        for mode in ("spectrum", "erp"):
            options = Options(mode=mode, demo=True, channel="Cz")
            run = Run(
                root / mode,
                make_config(
                    source,
                    recording_name=source.name,
                    web_mode=mode,
                    **options.configuration(),
                ),
            )
            if execute(run)["status"] != "success":
                raise RuntimeError(f"The {mode} fixture did not finish")
            export_run(run, args.output / mode)

        task = next(row for row in all_tasks() if row["id"] == "holdout-medium-15")
        source = make_bdf(root / "agent-fault-fixture.bdf", **task["fixture"])
        model = {"provider": "custom", "model": "offline-replay"}
        run = Run(
            root / "agent",
            make_config(
                source,
                recording_name=source.name,
                web_mode="agent",
                strategy="verified",
                instruction=task["instruction"],
                constraints=task["constraints"],
                fault=task["fault"],
                model_options=model,
            ),
        )
        chat = Chat(model, transport=Replay(task["recipe"]))
        if execute(run, chat=chat)["status"] != "interrupted":
            raise RuntimeError("The Agent replay did not reach its interruption")
        if execute(run, chat=chat)["status"] != "success":
            raise RuntimeError("The Agent replay did not recover")
        export_run(run, args.output / "agent")


if __name__ == "__main__":
    main()
