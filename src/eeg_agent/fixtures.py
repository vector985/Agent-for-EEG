"""Deterministic 24-bit BDF+ acceptance fixture."""

from pathlib import Path

import numpy as np
import pyedflib


def make_bdf(
    path,
    sfreq=256,
    *,
    seconds=20,
    amplitude=20,
    frequency=10,
    names=("Fp1", "Fp2", "Cz", "Oz"),
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(round(sfreq * seconds)) / sfreq
    waves = []
    for index, _ in enumerate(names):
        alpha = amplitude * (1 + index / 4) * np.sin(2 * np.pi * frequency * times)
        line = (
            45 * np.sin(2 * np.pi * 50 * times) if sfreq > 100 else np.zeros_like(times)
        )
        waves.append(alpha + line)
    headers = [
        {
            "label": f"EEG {name}",
            "dimension": "uV",
            "sample_frequency": sfreq,
            "physical_min": -200,
            "physical_max": 200,
            "digital_min": -8388608,
            "digital_max": 8388607,
            "transducer": "synthetic",
            "prefilter": "",
        }
        for name in names
    ]
    with pyedflib.EdfWriter(
        str(path), len(headers), file_type=pyedflib.FILETYPE_BDFPLUS
    ) as writer:
        from datetime import datetime

        writer.setStartdatetime(datetime(2000, 1, 1))
        writer.setSignalHeaders(headers)
        writer.writeSamples(waves)
        writer.writeAnnotation(1.0, 0.25, "synthetic marker")
    return path
