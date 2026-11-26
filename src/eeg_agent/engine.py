"""Persistent execution, verified artifacts and replayable steps."""

import json
import math
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from filelock import FileLock
from PIL import Image
from pydantic import ValidationError

from . import __version__
from .science import PLOT_SOURCES, TOOLS, EEGError, read_power


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(path):
    with path.open("rb") as stream:
        result = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def file_manifest(folder):
    return {
        path.name: digest(path) for path in sorted(folder.iterdir()) if path.is_file()
    }


def write_atomic(path, value):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


VERSION = {name: version(name) for name in ("numpy", "scipy", "mne", "matplotlib")}
VERSION["agent4eeg"] = __version__


class Run:
    def __init__(self, directory, config=None):
        self.directory = Path(directory).resolve()
        if config is None and not (self.directory / "run.sqlite3").is_file():
            raise EEGError("missing_run", "No run database at the requested directory")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(self.directory / "run.lock", timeout=0)
        self.database = self.directory / "run.sqlite3"
        if config is not None:
            with self.lock, closing(self.connect()) as db, db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, data TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, data TEXT NOT NULL);
                """)
                if db.execute("SELECT 1 FROM settings WHERE key='config'").fetchone():
                    raise EEGError(
                        "existing_run",
                        "Run directory is already initialized. Use resume or choose a new directory.",
                    )
                db.executemany(
                    "INSERT INTO settings VALUES (?, ?)",
                    [
                        ("config", encode(config)),
                        ("status", encode("pending")),
                        ("created", encode(now())),
                    ],
                )
        self.config = self.get("config")

    def connect(self):
        return sqlite3.connect(self.database, timeout=10)

    def get(self, name, default=None):
        with closing(self.connect()) as db:
            value = db.execute(
                "SELECT value FROM settings WHERE key=?", (name,)
            ).fetchone()
        return json.loads(value[0]) if value else default

    def set(self, name, value):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO settings VALUES (?,?)", (name, encode(value))
            )

    def event(self, event, db=None, **fields):
        line = encode({"time": now(), "event": event, **fields})
        if db is not None:
            db.execute("INSERT INTO events(data) VALUES (?)", (line,))
            return
        with closing(self.connect()) as connection, connection:
            connection.execute("INSERT INTO events(data) VALUES (?)", (line,))

    def events(self):
        with closing(self.connect()) as db:
            return [
                json.loads(row[0])
                for row in db.execute("SELECT data FROM events ORDER BY seq")
            ]

    def artifacts(self):
        with closing(self.connect()) as db:
            return {
                row[0]: json.loads(row[1])
                for row in db.execute("SELECT id,data FROM artifacts ORDER BY rowid")
            }

    def path(self, record):
        return self.directory / record["path"]

    def source(self):
        source = Path(self.config["source"])
        if not source.is_file() or digest(source) != self.config["sha256"]:
            raise EEGError(
                "source_changed",
                "Source file is missing or differs from the recorded SHA-256",
            )
        return source

    def verified(self, record, records):
        folder = self.path(record)
        if not folder.is_dir() or file_manifest(folder) != record["files"]:
            return False
        if record["parent"]:
            parent = records.get(record["parent"])
            return bool(
                parent
                and parent["files"] == record["input_files"]
                and self.verified(parent, records)
            )
        return True

    def _fault(self, tool, point):
        fault = self.config.get("fault")
        if (
            not fault
            or (fault["tool"], fault["point"]) != (tool, point)
            or any(e["event"] == "fault" for e in self.events())
        ):
            return False
        effect = fault["effect"]
        self.event("fault", tool=tool, point=point, effect=effect)
        if effect == "exit":
            os._exit(86)
        if effect == "interruption":
            raise InterruptedError("Injected checkpoint interruption")
        if effect == "transient":
            raise OSError("Injected transient I/O failure")
        return effect == "nan"

    def call(self, name, arguments, *, validate=True, recover=True):
        start = perf_counter()
        try:
            record, reused = self._call(
                name, arguments, validate=validate, recover=recover
            )
            response = {
                "status": "ok",
                "artifact_ids": [record["id"]],
                "summary": public_summary(record),
            }
            if reused:
                self.event(
                    "reuse",
                    tool=name,
                    arguments=record["parameters"],
                    artifact=record["id"],
                    elapsed_ms=round((perf_counter() - start) * 1000, 3),
                )
            return response
        except ValidationError as exc:
            issue = exc.errors(
                include_input=False, include_context=False, include_url=False
            )[0]
            error = EEGError(
                "invalid_parameters",
                issue["msg"],
                ".".join(map(str, issue["loc"])) or None,
            )
        except EEGError as exc:
            error = exc
        except InterruptedError:
            raise
        except OSError:
            error = EEGError("transient_io", "I/O failed while executing the tool")
        except (ValueError, RuntimeError, KeyError, IndexError, ArithmeticError):
            error = EEGError(
                "invalid_data",
                "The recording or derived data could not be processed by this tool",
            )
        self.event(
            "error",
            tool=name,
            arguments=arguments,
            error=error.info,
            elapsed_ms=round((perf_counter() - start) * 1000, 3),
        )
        return {"status": "error", "artifact_ids": [], "error": error.info}

    def _call(self, name, arguments, *, validate, recover):
        if name not in TOOLS:
            raise EEGError(
                "unknown_tool",
                "Tool is outside the registered tool set",
                "tool",
                list(TOOLS),
            )
        model, input_type, kind, function, _ = TOOLS[name]
        params = model.model_validate(arguments)
        effective = params.model_dump(mode="json")
        records = self.artifacts()
        parent = None
        if input_type:
            parent = records.get(params.source)
            if input_type == "dynamic":
                input_type = PLOT_SOURCES[params.kind]
                if params.channel and params.kind in {"bar", "topography"}:
                    raise EEGError(
                        "invalid_parameters",
                        "This plot uses every channel in its input power table",
                        "channel",
                    )
            if not parent or parent["kind"] != input_type:
                raise EEGError(
                    "wrong_input",
                    "Input artifact is missing or has the wrong type",
                    "source",
                    input_type,
                )
            if not self.verified(parent, records):
                raise EEGError(
                    "corrupt_artifact",
                    "Input failed its checksum or dependency verification",
                    "source",
                )
            source, input_files = self.path(parent), parent["files"]
        else:
            source, input_files = self.source(), {"source": self.config["sha256"]}
        self._enforce(name, effective)
        input_id = parent["id"] if parent else None
        key = sha256(
            encode([name, effective, input_id, input_files, VERSION, validate]).encode()
        ).hexdigest()
        start = perf_counter()
        if key in records:
            if self.verified(records[key], records):
                return records[key], True
            if not recover:
                raise EEGError(
                    "corrupt_artifact", "Committed artifact failed verification"
                )
            self.event("repair", tool=name, artifact=key)
        self.event("attempt", tool=name, arguments=effective, input_artifact=input_id)
        self._fault(name, "before")
        shelves = self.directory / "artifacts"
        shelves.mkdir(exist_ok=True)
        nonce = uuid4().hex
        temporary = shelves / f".{nonce}.tmp"
        temporary.mkdir()
        try:
            upstream = parent["metadata"] if parent else {}
            metadata = (
                function(params, source, temporary, upstream)
                if name == "plot"
                else function(params, source, temporary)
            )
            if not parent:
                self.source()
            if name == "crop":
                metadata["start_seconds"] = (
                    upstream.get("start_seconds", 0) + metadata["crop_seconds"][0]
                )
            else:
                metadata.setdefault("start_seconds", upstream.get("start_seconds", 0))
            if name == "bandpower":
                metadata["positions"] = upstream.get("positions", {})
            if self._fault(name, "after_write"):
                with np.load(temporary / "psd.npz") as raw:
                    values = dict(raw)
                values["density"][0, 0] = np.nan
                np.savez_compressed(temporary / "psd.npz", **values)
            if validate:
                validate_output(kind, temporary, metadata, upstream)
            files = file_manifest(temporary)
            if not files:
                raise EEGError("missing_output", "Tool generated no output files")
            for file in temporary.iterdir():
                with file.open("r+b") as stream:
                    os.fsync(stream.fileno())
            published = shelves / f"{name}-{key[:10]}-{nonce[:12]}"
            temporary.replace(published)
            self._fault(name, "after_publish")
            record = {
                "id": key,
                "path": published.relative_to(self.directory).as_posix(),
                "kind": kind,
                "tool": name,
                "parameters": effective,
                "parent": input_id,
                "input_files": input_files,
                "files": files,
                "metadata": metadata,
                "version": VERSION,
                "validated": validate,
            }
            with closing(self.connect()) as db, db:
                db.execute(
                    "INSERT OR REPLACE INTO artifacts VALUES (?,?)",
                    (key, encode(record)),
                )
                self.event(
                    "commit",
                    db=db,
                    tool=name,
                    arguments=effective,
                    artifact=key,
                    input_artifact=input_id,
                    files=files,
                    validated=validate,
                    elapsed_ms=round((perf_counter() - start) * 1000, 3),
                )
            self._fault(name, "after_commit")
            return record, False
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

    def _enforce(self, name, effective):
        config = self.config.get("constraints", {})
        if name in config.get("forbidden", []):
            raise EEGError(
                "task_conflict",
                "This operation is prohibited by the user request",
                "tool",
            )
        for field, expected in config.get("parameters", {}).get(name, {}).items():
            if effective.get(field) != expected:
                raise EEGError(
                    "task_conflict",
                    "Argument conflicts with the user request",
                    field,
                    expected,
                )

    def finish(self, state, error=None, targets=None):
        self.set(
            "outcome", {"status": state, "error": error, "artifacts": targets or []}
        )
        self.set("status", state)
        self.report()
        return self.get("outcome")

    def report(self):
        outcome = self.get("outcome", {})
        records = self.artifacts()
        lines = [
            "# EEG analysis",
            "",
            f"- Status {self.get('status')}",
            f"- Source `{Path(self.config['source']).name}`",
            f"- SHA-256 `{self.config['sha256']}`",
            f"- Started {self.get('created')}",
            f"- Dependencies `{encode(VERSION)}`",
            "",
        ]
        if self.config.get("instruction"):
            lines += ["## Request", "", self.config["instruction"], ""]
        if self.config.get("constraints"):
            lines += [
                "## Task constraints",
                "",
                f"`{encode(self.config['constraints'])}`",
                "",
            ]
        if outcome.get("error"):
            lines += ["## Error", "", f"`{encode(outcome['error'])}`", ""]
        lines += ["## Committed steps", ""]
        for record in records.values():
            parameters = {
                name: value
                for name, value in record["parameters"].items()
                if name != "source"
            }
            metadata = record["metadata"]
            rendered = {
                key: value for key, value in metadata.items() if key != "positions"
            }
            lines += [
                f"### {record['tool']}",
                "",
                f"Parameters `{encode(parameters)}`",
                "",
                f"Results `{encode(rendered)}`",
                "",
            ]
            for filename in record["files"]:
                lines.append(f"- [{filename}]({record['path']}/{filename})")
            lines.append("")
        lines += ["Execution history [events.jsonl](events.jsonl)", ""]
        write_atomic(self.directory / "report.md", "\n".join(lines))
        write_atomic(
            self.directory / "events.jsonl",
            "".join(encode(event) + "\n" for event in self.events()),
        )


def public_summary(record):
    allowed = {
        "sfreq",
        "samples",
        "duration",
        "channels",
        "channel_types",
        "annotation_count",
        "bads",
        "kind",
        "crop_seconds",
        "start_seconds",
        "reference_channels",
        "resolution_hz",
        "band_hz",
        "relative_to_hz",
        "window_seconds",
        "trial_counts",
        "units",
    }
    return {
        "kind": record["kind"],
        **{k: v for k, v in record["metadata"].items() if k in allowed},
    }


def validate_output(kind, folder, metadata, upstream):
    valid = True
    if kind in {"welch", "stft"}:
        with np.load(
            folder / ("psd.npz" if kind == "welch" else "stft.npz")
        ) as spectrum:
            freq, density, channels = (
                spectrum["freq"],
                spectrum["density"],
                spectrum["channels"].tolist(),
            )
            valid = (
                channels == upstream["channels"]
                and freq.ndim == 1
                and len(freq) >= 2
                and freq[0] == 0
                and np.allclose(
                    freq, np.fft.rfftfreq(metadata["nfft"], 1 / metadata["sfreq"])
                )
                and density.shape[:2] == (len(channels), len(freq))
                and np.isfinite(density).all()
                and np.all(density >= 0)
            )
            if kind == "stft":
                times = spectrum["time"]
                valid = (
                    valid
                    and density.ndim == 3
                    and density.shape[2] == len(times) > 0
                    and np.isfinite(times).all()
                    and np.all(np.diff(times) > 0)
                )
            else:
                valid = valid and density.ndim == 2
    elif kind == "bandpower":
        rows = read_power(folder)
        low, high = metadata["band_hz"]
        valid = [row["channel"] for row in rows] == upstream["channels"] and all(
            row["unit"] == metadata["units"]
            and float(row["low_hz"]) == low
            and float(row["high_hz"]) == high
            and math.isfinite(float(row["power"]))
            and float(row["power"]) >= 0
            and (metadata["units"] != "fraction" or float(row["power"]) <= 1 + 1e-10)
            for row in rows
        )
    elif kind == "epochs":
        valid = (
            metadata["channels"] == upstream["channels"]
            and all(
                0 < count <= metadata["event_counts"][label]
                for label, count in metadata["retained_counts"].items()
            )
            and (folder / "events-epo.fif").is_file()
        )
    elif kind == "erp":
        with np.load(folder / "erp.npz") as result:
            times, amplitudes = result["times"], result["amplitude"]
            expected = len(metadata["conditions"]) + bool(metadata["contrast"])
            valid = (
                result["channels"].tolist()
                == metadata["channels"]
                == upstream["channels"]
                and times.ndim == 1
                and len(times) >= 2
                and np.allclose(np.diff(times), 1 / upstream["sfreq"])
                and np.allclose(times[[0, -1]], upstream["window_seconds"])
                and amplitudes.shape
                == (expected, len(metadata["channels"]), len(times))
                and np.isfinite(amplitudes).all()
                and metadata["trial_counts"]
                == [
                    upstream["retained_counts"][label]
                    for label in metadata["conditions"]
                ]
                and (
                    expected == 1
                    or np.array_equal(amplitudes[2], amplitudes[0] - amplitudes[1])
                )
            )
    elif kind == "figure":
        with Image.open(next(folder.glob("*.png"))) as image:
            image.verify()
        valid = set(metadata["channels"]).issubset(upstream["channels"])
    if not valid:
        raise EEGError(
            "invalid_output",
            "Output failed its channel, numerical or file integrity check",
        )
