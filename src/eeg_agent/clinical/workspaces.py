"""Read-only input directories and the managed workspace output boundary."""

import re
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
from threading import RLock
from uuid import uuid4

from flask import jsonify, request
from pydantic import ConfigDict, Field, ValidationError

from ..engine import encode, write_atomic
from .contracts import ClinicalError, Params
from .ingest import MANAGED_DIRECTORY, recording_files
from .mat_eeg import read_hs_member


def checked_path(path):
    """Reject redirected components, including Windows directory junctions."""
    try:
        if path.resolve() == path:
            return path
    except (OSError, RuntimeError):
        pass
    raise ClinicalError("工作区路径指向了其他位置，已阻止访问。")


class Workspace(Params):
    model_config = ConfigDict(extra="ignore")  # Accept saved rows from before EEGAGENT.

    id: str
    name: str
    path: str | None = None


class WorkspaceList(Params):
    workspaces: list[Workspace]


class LoadWorkspace(Params):
    path: str = Field(min_length=1, max_length=750)
    name: str = Field(default="", max_length=65)


class Workspaces:
    def __init__(self, settings, dataset, additional=()):
        self.settings = checked_path(Path(settings))
        self.lock = RLock()
        self.entries = {
            "real": Workspace(
                id="real", name="本地卒中记录", path=str(Path(dataset).resolve())
            ),
            "demo": Workspace(id="demo", name="合成演示"),
        }
        for identifier, name, path in additional:
            if Path(path).is_dir():
                self.entries[identifier] = Workspace(
                    id=identifier, name=name, path=str(Path(path).resolve())
                )
        for workspace in self.entries.values():
            if workspace.path:
                self._check_layout(Path(workspace.path))
        if self.settings.is_file():
            try:
                saved = WorkspaceList.model_validate_json(
                    self.settings.read_text(encoding="utf-8")
                )
            except (OSError, ValidationError):
                saved = WorkspaceList(workspaces=[])
            for row in saved.workspaces:
                if re.fullmatch(r"ws-[a-f0-9]{32}", row.id) and row.path:
                    self.entries[row.id] = row

    def get(self, key):
        with self.lock:
            if key not in self.entries:
                raise ClinicalError("工作区不存在。请从工作区列表重新加载。")
            return self.entries[key]

    def _check_layout(self, path):
        metadata = self.settings.parent.parent
        if (metadata.is_relative_to(path) or path.is_relative_to(metadata)
            or MANAGED_DIRECTORY.casefold() in (part.casefold() for part in path.parts)):
            raise ClinicalError("数据目录需与工作台运行目录分开，且不能位于 EEGAGENT 内。")

    def input_root(self, key):
        workspace = self.get(key)
        if not workspace.path:
            return checked_path(self.settings.parent / "_demo")
        root = Path(workspace.path)
        self._check_layout(root)
        return checked_path(root)

    def managed(self, key, area=None, *, create=False):
        if area not in {None, "runs", "copies", "fixtures"} or area == "fixtures" and key != "demo":
            raise ValueError("Unknown workspace storage area")
        root = self.input_root(key)
        folder = checked_path(root / MANAGED_DIRECTORY)
        if area:
            folder = checked_path(folder / area)
        if create:
            if key == "demo":
                root.mkdir(parents=True, exist_ok=True)
            if not root.is_dir():
                raise ClinicalError("工作区目录不可用，无法创建 EEGAGENT。")
            try:
                checked_path(root / MANAGED_DIRECTORY).mkdir(exist_ok=True)
                if area:
                    folder.mkdir(exist_ok=True)
            except OSError as exc:
                raise ClinicalError("无法创建 EEGAGENT，请检查磁盘和目录的系统权限。") from exc
            checked_path(folder)
        return folder

    def copy_records(self, key, records):
        root = self.managed(key, "fixtures") if key == "demo" else self.input_root(key)
        destination = self.managed(key, "copies", create=True)
        files = set()
        members = set()
        for record in records:
            paths = recording_files(record)
            if record.archive_member:
                members.add((record.path, record.archive_member))
                paths = paths[1:]
            files.update(paths)
        identifier = uuid4().hex
        try:
            with TemporaryDirectory(prefix=".copy-", dir=destination) as stage:
                for path in sorted(files):
                    checked_path(path)
                    target = Path(stage) / path.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copyfile(path, target)
                for archive, member in sorted(members):
                    checked_path(archive)
                    payload = read_hs_member(archive, member)
                    target = Path(stage) / archive.relative_to(root) / member
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(payload)
                Path(stage).rename(checked_path(destination / identifier))
        except (OSError, BadZipFile, KeyError) as exc:
            raise ClinicalError("记录副本未保存，请检查源文件和磁盘空间。") from exc
        return {"files": len(files) + len(members), "folder": f"{MANAGED_DIRECTORY}/copies/{identifier}"}

    def list(self):
        with self.lock:
            return [row.model_dump() for row in self.entries.values()]

    def keys(self):
        with self.lock:
            return tuple(self.entries)

    def _commit(self, row):
        entries = {**self.entries, row.id: row}
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(
            checked_path(self.settings),
            encode(WorkspaceList(workspaces=list(entries.values())).model_dump()),
        )
        self.entries = entries
        return row

    def load(self, form):
        path = Path(form.path.strip().strip('"'))
        if not path.is_absolute() or str(path).startswith(("\\\\", "//")):
            raise ClinicalError("请填写本机磁盘上的绝对目录路径。")
        try:
            path = path.resolve(strict=True)
        except OSError:
            raise ClinicalError("工作区目录无法访问。") from None
        if (
            not path.is_dir()
            or path == path.parent
            or str(path).startswith(("\\\\", "//"))
        ):
            raise ClinicalError("请选择一个本地数据文件夹。")
        self._check_layout(path)
        with self.lock:
            existing = next(
                (
                    row
                    for row in self.entries.values()
                    if row.path and Path(row.path) == path
                ),
                None,
            )
            if existing:
                self.managed(existing.id, create=True)
                return existing
            name = form.name.strip() or path.name[:65]
            try:
                checked_path(path / MANAGED_DIRECTORY).mkdir(exist_ok=True)
            except OSError as exc:
                raise ClinicalError("无法创建 EEGAGENT，请检查磁盘和目录的系统权限。") from exc
            return self._commit(
                Workspace(
                    id="ws-" + uuid4().hex,
                    name=name,
                    path=str(path),
                )
            )

def register_workspaces(api, registry):
    def parse(schema):
        request.max_content_length = 8192
        try:
            return schema.model_validate(request.get_json())
        except ValidationError:
            raise ClinicalError("工作区设置字段无效。") from None

    @api.get("/workspaces")
    def workspaces():
        return jsonify(workspaces=registry.list())

    @api.post("/workspaces")
    def load_workspace():
        return jsonify(registry.load(parse(LoadWorkspace)).model_dump())
