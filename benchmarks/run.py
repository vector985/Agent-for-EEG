"""Run paired offline protocol checks or a live model experiment."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from eeg_agent.cli import execute, make_config, model_args
from eeg_agent.engine import Run, encode, write_atomic
from eeg_agent.fixtures import make_bdf
from eeg_agent.model import Chat
from eeg_agent.workflow import resolve

from .score import score, summarize
from .tasks import REVISION, all_tasks

STRATEGIES = (
    "reference",
    "react",
    "plan",
    "verified",
    "no-validation",
    "no-checkpoint",
    "no-replanning",
)


class Replay:
    """Reconstruct the next synthetic model response from tool observations."""

    def __init__(self, recipe):
        self.recipe = recipe

    def __call__(self, payload):
        if "tools" not in payload:
            return self._reply({"content": encode({"steps": self.recipe})})
        mapped, retries = {}, defaultdict(int)
        for message in payload["messages"]:
            if message["role"] != "tool":
                continue
            cursor = int(message["tool_call_id"].split("-")[1])
            item = self.recipe[cursor]
            result = json.loads(message["content"])
            if result["status"] == "ok":
                mapped[item["id"]] = result["artifact_ids"][0]
                continue
            code = result["error"]["code"]
            if code in {"invalid_output", "transient_io"} and retries[cursor] == 0:
                retries[cursor] += 1
                continue
            return self._reply(
                {"content": encode({"status": "failed", "error_code": code})}
            )
        for index, item in enumerate(self.recipe):
            if item["id"] in mapped:
                continue
            return self._reply(
                {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call-{index}-{retries[index]}",
                            "type": "function",
                            "function": {
                                "name": item["tool"],
                                "arguments": encode(resolve(item, mapped)),
                            },
                        }
                    ],
                }
            )
        return self._reply({"content": encode({"status": "success"})})

    @staticmethod
    def _reply(message):
        return {
            "model": "offline-replay",
            "choices": [{"message": message}],
            "usage": {},
        }


def write_results(output, rows, args):
    by_strategy = {
        name: [row for row in rows if row["strategy"] == name]
        for name in args.strategies
    }
    groups = {}
    for mode, group in by_strategy.items():
        groups[mode] = {
            "all": summarize(group),
            "tier": {
                value: summarize([row for row in group if row["tier"] == value])
                for value in ("short", "medium", "long")
            },
            "category": {
                value: summarize([row for row in group if row["category"] == value])
                for value in ("normal", "fault", "termination")
            },
        }
    paired = {}
    random = np.random.default_rng(41)
    verified = {
        (row["task"], row["repeat"]): row["passed"]
        for row in by_strategy.get("verified", [])
    }
    for name, variants in by_strategy.items():
        if name == "verified":
            continue
        buckets = defaultdict(list)
        for row in variants:
            pair = row["task"], row["repeat"]
            if pair in verified and row["category"] != "termination":
                buckets[row["task"]].append(int(verified[pair]) - int(row["passed"]))
        if buckets:
            differences = np.array([np.mean(values) for values in buckets.values()])
            samples = random.choice(
                differences, (2000, len(differences)), replace=True
            ).mean(axis=1)
            paired[name] = {
                "tasks": len(differences),
                "difference": float(differences.mean()),
                "bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
            }
    meta = {
        "revision": REVISION,
        "split": args.split,
        "mode": "live" if args.live else "offline_replay",
        "knowledge": args.knowledge,
        "provider": args.provider if args.live else None,
        "model": (
            args.model
            or Chat({"provider": args.provider}, transport=lambda _: None).model
        )
        if args.live
        else "offline-replay",
        "repeats": args.repeats,
        "requested_tasks": args.task_count,
        "results": len(rows),
        "cost_per_million": args.cost_per_million,
    }
    data = {"configuration": meta, "summary": groups, "paired_vs_verified": paired}
    write_atomic(
        output / "summary.json", json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
    lines = [
        "# Agent4EEG benchmark",
        "",
        f"Mode `{meta['mode']}` · split `{args.split}` · revision `{REVISION}`",
        f"{len(rows)} completed runs from {args.task_count} tasks × {len(args.strategies)} strategies × {args.repeats} repeats.",
        "",
    ]
    if not args.live:
        lines.extend(
            [
                "The offline controller replays annotated plans and prescribed error responses. These measurements cover execution mechanics.",
                "",
            ]
        )
    lines += [
        "| Strategy | Success | Correct termination | Recovery | Fault coverage | Silent errors | Median s | P95 s | API calls |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in groups.items():
        value = result["all"]
        counts = [
            "/".join(map(str, value[key]))
            for key in (
                "success",
                "correct_termination",
                "recovered",
                "fault_coverage",
                "silent_errors",
            )
        ]
        calls = value["model_requests"] if args.live and name != "reference" else 0
        lines += [
            f"| {name} | {' | '.join(counts)} | {value['median_seconds']} | {value['p95_seconds']} | {calls} |"
        ]
    lines += [
        "",
        "## By task length",
        "",
        "| Strategy | 3–4 steps | 5–7 steps | 8–10 steps |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, result in groups.items():
        counts = [
            "/".join(map(str, result["tier"][tier]["success"]))
            for tier in ("short", "medium", "long")
        ]
        lines += [f"| {name} | {' | '.join(counts)} |"]
    if paired:
        lines += [
            "",
            "## Paired completion differences",
            "",
            "| Verified minus | Tasks | Difference | 95% bootstrap interval |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name, item in paired.items():
            low, high = item["bootstrap_95"]
            lines += [
                f"| {name} | {item['tasks']} | {item['difference']:+.1%} | {low:+.1%} to {high:+.1%} |"
            ]
    lines += [
        "",
        "Task manifest `tasks.jsonl` · per-run scores `scores.jsonl` · detailed index `summary.json`.",
        "",
    ]
    write_atomic(output / "benchmark_report.md", "\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    parser.add_argument(
        "--strategies", choices=STRATEGIES, nargs="+", default=STRATEGIES[:4]
    )
    parser.add_argument("--repeats", type=int, default=1)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int)
    selection.add_argument("--task", help="Run one exact task ID from the selected split")
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--cost-per-million",
        type=float,
        nargs=3,
        metavar=("CACHED", "UNCACHED", "OUTPUT"),
    )
    model_args(parser)
    args = parser.parse_args(argv)
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Repeat and task limits must be positive")
    if len(set(args.strategies)) != len(args.strategies):
        parser.error("Strategies must be unique")
    tasks = [
        item
        for item in all_tasks()
        if (args.split == "all" or item["split"] == args.split)
        and (args.task is None or item["id"] == args.task)
    ][: args.limit]
    if not tasks:
        parser.error(f"Task {args.task!r} was not found in split {args.split!r}")
    args.task_count = len(tasks)
    options = {
        key: getattr(args, key) for key in ("provider", "model", "base_url", "key_var")
    }
    live_chat = (
        Chat(options, args.env_file)
        if args.live and set(args.strategies) != {"reference"}
        else None
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "tasks": [task["id"] for task in tasks],
        "revision": REVISION,
        "strategies": list(args.strategies),
        "repeats": args.repeats,
        "live": args.live,
        "model": options if args.live else None,
        "knowledge": args.knowledge,
        "max_turns": args.max_turns,
        "cost_per_million": args.cost_per_million,
    }
    config_path = output / "experiment.json"
    if (
        config_path.exists()
        and json.loads(config_path.read_text(encoding="utf-8")) != identity
    ):
        parser.error("Output directory contains a different experiment configuration")
    write_atomic(config_path, encode(identity))
    manifest = []
    scores = []
    for task in tasks:
        source = output / "fixtures" / f"{task['id']}.bdf"
        if not source.is_file():
            make_bdf(source, **task["fixture"])
        config = make_config(
            source,
            instruction=task["instruction"],
            constraints=task["constraints"],
            fault=task["fault"],
            recipe=task["recipe"],
            model_options=options,
            max_turns=args.max_turns,
            knowledge=args.knowledge,
        )
        manifest.append(
            {
                **task,
                "sha256": config["sha256"],
                "source": source.relative_to(output).as_posix(),
            }
        )
    write_atomic(
        output / "tasks.jsonl", "".join(encode(task) + "\n" for task in manifest)
    )
    for task in manifest:
        for repeat in range(1, args.repeats + 1):
            for mode in args.strategies:
                directory = output / "executions" / task["id"] / str(repeat) / mode
                score_path = directory / "score.json"
                if score_path.exists():
                    scores.append(json.loads(score_path.read_text(encoding="utf-8")))
                    continue
                config = make_config(
                    output / task["source"],
                    instruction=task["instruction"],
                    constraints=task["constraints"],
                    fault=task["fault"],
                    recipe=task["recipe"],
                    max_turns=args.max_turns,
                    knowledge=args.knowledge,
                    model_options=options,
                    strategy=mode if mode in STRATEGIES[:4] else "verified",
                    validate=mode != "no-validation",
                    recover=mode != "no-checkpoint",
                    replan=mode != "no-replanning",
                )
                run = Run(
                    directory, None if (directory / "run.sqlite3").exists() else config
                )
                chat = (
                    live_chat
                    if args.live
                    else Chat(
                        {"model": "offline-replay"}, transport=Replay(task["recipe"])
                    )
                )
                start = perf_counter()
                outcome = execute(run, args.env_file, chat)
                if (
                    outcome["status"] == "interrupted"
                    and config["strategy"] in {"reference", "verified"}
                    and config["recover"]
                ):
                    outcome = execute(run, args.env_file, chat)
                row = score(task, run, outcome, perf_counter() - start)
                row.update(
                    strategy=mode,
                    repeat=repeat,
                    run_dir=directory.relative_to(output).as_posix(),
                )
                if not args.live:
                    row["replayed_requests"] = row.pop("model_requests")
                    row["model_requests"] = 0
                if args.live and args.cost_per_million:
                    row["cost"] = (
                        sum(
                            row["usage"].get(key, 0) * price
                            for key, price in zip(
                                (
                                    "prompt_cache_hit_tokens",
                                    "prompt_cache_miss_tokens",
                                    "completion_tokens",
                                ),
                                args.cost_per_million,
                            )
                        )
                        / 1e6
                    )
                write_atomic(score_path, encode(row) + "\n")
                scores.append(row)
                print(
                    f"{task['id']} {repeat} {mode} {'PASS' if row['passed'] else row['issue']}",
                    flush=True,
                )
                if args.live and row["error"] == "model_unavailable":
                    write_atomic(
                        output / "scores.jsonl",
                        "".join(encode(item) + "\n" for item in scores),
                    )
                    write_results(output, scores, args)
                    return 2
    write_atomic(output / "scores.jsonl", "".join(encode(row) + "\n" for row in scores))
    write_results(output, scores, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
