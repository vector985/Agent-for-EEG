"""Versioned references and the tool dependency graph for optional planning context."""

import re

REVISION = "2026-11-24"
REFERENCES = [
    (
        "notch line powerline frequency Hz 工频 陷波",
        "Use the requested equipment mains frequency. A digital notch must be below Nyquist; resampling cannot restore frequencies absent from the original signal.",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.iirnotch.html",
    ),
    (
        "welch psd spectral window resolution power 功率谱 窗长",
        "Welch resolution is fs/nfft. A longer segment improves spacing and reduces the number of averaging windows; a segment must fit in the selected interval.",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html",
    ),
    (
        "alpha bandpower relative absolute 频段 功率 相对 α",
        "Agent4EEG defaults to 8–13 Hz alpha. The user's edges take precedence. Integrate the density over the requested band; relative power uses a positive enclosing reference band.",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html",
    ),
    (
        "reference rereference average bad channel 重参考 坏道",
        "An average reference uses the good EEG channels present at the time of rereferencing. Select reference channels and preprocessing order explicitly when they matter.",
        "https://mne.tools/stable/auto_tutorials/preprocessing/55_setting_eeg_reference.html",
    ),
    (
        "STFT spectrogram time frequency 时频",
        "STFT time bins depend on the window and hop. The tool computes complete windows and one-sided power densities.",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html",
    ),
    (
        "topography electrodes montage topomap 地形图 电极",
        "Topography requires channel names mapped to valid electrode positions. Do not assign a standard montage without a compatible recording and user authorization.",
        "https://mne.tools/stable/generated/mne.viz.plot_topomap.html",
    ),
]


def context(instruction, mode):
    if mode == "off":
        return {}
    terms = set(re.findall(r"[a-z0-9_]+", instruction.lower()))
    ranked = []
    for keywords, text, source in REFERENCES:
        keys = keywords.lower().split()
        score = sum(
            key in terms or (not key.isascii() and key in instruction) for key in keys
        )
        if score:
            ranked.append(
                (score, {"text": text, "source": source, "revision": REVISION})
            )
    result = {
        "references": [
            item for _, item in sorted(ranked, key=lambda item: -item[0])[:3]
        ]
    }
    if mode == "graph":
        from .science import PLOT_SOURCES, TOOLS

        result["dependencies"] = [
            {"tool": name, "consumes": incoming, "produces": outgoing}
            for name, (_, incoming, outgoing, _, _) in TOOLS.items()
        ]
        result["plot_inputs"] = PLOT_SOURCES
        result["conditions"] = {
            "notch": "hz < original sampling Hz/2",
            "topography": "valid montage positions",
            "welch": "at least four samples per window and recording at least one window",
            "bandpower": "band edges lie on or within PSD grid; width at least one bin",
        }
    return result
