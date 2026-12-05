"""Synthetic trials for offline rehearsal and numerical validation."""

import os
from datetime import date, timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyedflib

from .ingest import CatalogRecord


def demo_catalog(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    sfreq = 256
    seconds = 36
    names = ("F3", "F4", "C3", "C4", "CZ", "O1", "O2", "M1", "M2", "VEOG")
    t = np.arange(seconds * sfreq) / sfreq
    anchors = list(range(4, 33, 4))
    roles = {
        "stimulus_onset": ["left-task", "right-task"],
        "movement_end": ["task-end"],
    }
    headers = [
        {
            "label": name,
            "dimension": "uV",
            "sample_frequency": sfreq,
            "physical_min": -600,
            "physical_max": 600,
            "digital_min": -8388608,
            "digital_max": 8388607,
            "transducer": "",
            "prefilter": "",
        }
        for name in names
    ]
    rows = []
    for subject in range(1, 7):
        for index, session in enumerate(("pre", "post")):
            identifier = f"D{subject:02d}"
            file = root / f"{identifier}_{session}.bdf"
            if not file.exists():
                rng = np.random.default_rng(2026 + subject * 2 + index)
                wave = rng.normal(0, 1.2, size=(len(names), t.size))
                wave += np.array([4, 5, 9, 11, 6, 4, 5, 2, 2, 1])[:, None] * np.sin(
                    2 * np.pi * 10 * t
                )
                wave += np.array([2, 2, 4, 5, 2, 2, 3, 1, 1, 1])[:, None] * np.sin(
                    2 * np.pi * 20 * t
                )
                for trial, anchor in enumerate(anchors):
                    region = (t >= anchor) & (t < anchor + 2)
                    motor = 2 + trial % 2
                    wave[motor, region] *= 0.85 - 0.2 * index - subject * 0.025
                    wave[motor, region] += 5 * np.exp(
                        -(((t[region] - anchor - 0.21) / 0.09) ** 2)
                    )
                if subject == 1:
                    wave[-1, int(12.2 * sfreq)] = 215
                temp = root / f".{uuid4().hex}.bdf"
                try:
                    with pyedflib.EdfWriter(
                        str(temp), len(names), file_type=pyedflib.FILETYPE_BDFPLUS
                    ) as writer:
                        writer.setSignalHeaders(headers)
                        writer.writeSamples(wave)
                        for trial, anchor in enumerate(anchors):
                            writer.writeAnnotation(
                                anchor,
                                0,
                                "left-task" if trial % 2 == 0 else "right-task",
                            )
                            writer.writeAnnotation(anchor + 2, 0, "task-end")
                    os.replace(temp, file)
                finally:
                    temp.unlink(missing_ok=True)
            rows.append(
                CatalogRecord(
                    f"demo-{identifier}-{session}",
                    file,
                    identifier,
                    session,
                    "motor-imagery",
                    "demo-A" if subject <= 3 else "demo-B",
                    "合成参考",
                    "left" if subject % 2 else "right",
                    "synthetic",
                    synthetic=True,
                    event_roles=roles,
                    acq_date=(date(2026, 11, 7 + subject) if not index
                              else date(2026, 12, 1) - timedelta(days=6 - subject)).isoformat(),
                    visit_role="admission" if not index else "followup",
                )
            )
    return rows
