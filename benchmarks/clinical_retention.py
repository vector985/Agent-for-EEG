"""List or archive one finished analysis without touching source recordings."""

import argparse
from pathlib import Path
from shutil import rmtree
from uuid import UUID

from eeg_agent.clinical.workspaces import checked_path

from .stroke_review import read


FINISHED = {"complete", "needs_review", "failed", "cancelled"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--archive", type=UUID, metavar="RUN")
    action.add_argument("--restore", type=UUID, metavar="RUN")
    action.add_argument("--purge-archived", type=UUID, metavar="RUN")
    args = parser.parse_args()
    workspace = checked_path(args.workspace.absolute())
    if not workspace.is_dir():
        parser.error("workspace directory does not exist")
    runs = checked_path(workspace / "EEGAGENT" / "runs")
    archive = checked_path(workspace / "EEGAGENT" / "archive")
    if args.purge_archived:
        src = checked_path(archive / str(args.purge_archived))
        if not src.is_dir() or read(checked_path(src / "status.json"))["state"] not in FINISHED:
            parser.error("purge requires one finished run in the archive")
        rmtree(src)
        return
    if args.archive or args.restore:
        origin, destination = (runs, archive) if args.archive else (archive, runs)
        name = str(args.archive or args.restore)
        src, dst = checked_path(origin / name), checked_path(destination / name)
        if not src.is_dir() or dst.exists():
            parser.error("run is missing or the destination already exists")
        if read(checked_path(src / "status.json"))["state"] not in FINISHED:
            parser.error("archive and restore require a finished run")
        destination.mkdir(exist_ok=True)
        src.rename(dst)
        print(dst)
        return
    for folder in (runs, archive):
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_symlink() or not path.is_dir() or path.resolve() != path:
                    continue
                try:
                    UUID(path.name)
                    state = read(checked_path(path / "status.json"))["state"]
                except (ValueError, OSError, KeyError):
                    continue
                size = sum(item.stat().st_size for item in path.iterdir()
                           if item.resolve() == item and item.is_file())
                print(folder.name, path.name, state, size)


if __name__ == "__main__":
    main()
