"""Runtime contracts shared by the clinical tools and workbench."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ClinicalError(ValueError):
    """A data or precondition problem that can be shown in the local trace."""


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class IngestConfig(Params):
    reference: str | None = Field(None, max_length=80)
    trigger_map: dict[int, str] = Field(default_factory=dict)
    montage: str | None = "standard_1020"


class ProtocolConfig(Params):
    mode: Literal["event_locked", "interval", "sliding", "resting"] = "sliding"
    alignment: Literal[
        "stimulus_onset",
        "button_response",
        "movement_end",
        "bci_last_detection",
        "custom",
    ] = "custom"
    event_labels: list[str] = Field(default_factory=list, max_length=32)
    start_event: str | None = None
    end_event: str | None = None
    baseline_window: tuple[float, float] | None = None
    analysis_window: tuple[float, float] = (0, 2)
    recording_window_s: tuple[float, float] | None = None
    window_seconds: float = Field(4, gt=0, le=300)
    step_seconds: float = Field(4, gt=0, le=300)
    rest_condition: Literal["eyes_open", "eyes_closed", "unspecified"] = "unspecified"
    min_valid_trials: int = Field(3, ge=1, le=10000)

    @model_validator(mode="after")
    def check(self):
        if self.analysis_window[0] >= self.analysis_window[1]:
            raise ValueError("分析窗起点必须早于终点")
        if (
            self.recording_window_s
            and not 0 <= self.recording_window_s[0] < self.recording_window_s[1]
        ):
            raise ValueError("记录时段要求 0 ≤ 起点 < 终点")
        if self.baseline_window and (
            self.baseline_window[0] >= self.baseline_window[1]
            or self.baseline_window[1] > 0
        ):
            raise ValueError("基准窗必须有正时长并在 t=0 前结束")
        if self.mode == "interval" and (
            not self.start_event
            or not self.end_event
            or self.start_event == self.end_event
        ):
            raise ValueError("区间模式需要两个不同的起止事件标签")
        return self


class QCConfig(Params):
    bandpass: tuple[float, float] | None = None
    notch_hz: float | None = Field(50, gt=0)
    reference: Literal["keep", "car", "mastoid"] = "keep"
    mastoids: tuple[str, str] = ("M1", "M2")
    bad_channel_policy: Literal["drop", "interpolate"] = "drop"
    flat_std_uv: float = Field(0.1, ge=0)
    line_noise_ratio: float | None = Field(12, gt=0)
    artifact_scope: Literal["analysis_channels", "all_eeg"] = "analysis_channels"
    artifact_peak_to_peak_uv: float | None = Field(150, gt=0)
    eog_peak_to_peak_uv: float | None = Field(150, gt=0)

    @model_validator(mode="after")
    def check(self):
        if self.bandpass and not 0 < self.bandpass[0] < self.bandpass[1]:
            raise ValueError("带通边界需要满足 0 < 低频 < 高频")
        if self.mastoids[0].upper() == self.mastoids[1].upper():
            raise ValueError("双侧乳突必须是两个不同通道")
        return self


Band = Literal["Delta", "Theta", "Alpha", "Beta", "Low-Gamma"]
Feature = Literal[
    "compute_psd",
    "compute_erp",
    "compute_timefreq_erd_ers",
    "compute_connectivity",
    "compute_lateralization",
]
Pair = tuple[str, str]
STANDARD_PAIRS: list[Pair] = [("C3", "C4"), ("F3", "F4"), ("O1", "O2")]


class FeatureParams(Params):
    channels: list[str] = Field(default_factory=list, max_length=64)
    bands: list[Band] = Field(
        default_factory=lambda: ["Delta", "Theta", "Alpha", "Beta", "Low-Gamma"],
        min_length=1,
        max_length=5,
    )


class PSDConfig(FeatureParams):
    welch_seconds: float = Field(2, ge=0.5, le=30)


class ERPConfig(FeatureParams):
    peak: Literal["positive", "negative", "absolute"] = "absolute"


class TimeFrequencyConfig(FeatureParams):
    method: Literal["stft", "morlet"] = "stft"
    stft_seconds: float = Field(0.25, ge=0.125, le=2)
    morlet_cycles: float = Field(2, ge=2, le=10)


class ConnectivityConfig(FeatureParams):
    method: Literal["coherence", "plv", "wpli"] = "coherence"
    pairs: list[Pair] = Field(
        default_factory=lambda: list(STANDARD_PAIRS), min_length=1, max_length=24
    )
    min_seconds: float = Field(8, ge=4, le=600)
    block_seconds: float = Field(2, ge=1, le=30)
    min_blocks: int = Field(4, ge=3, le=500)


class LateralizationConfig(FeatureParams):
    method: Literal["bsi", "li"] = "bsi"
    pairs: list[Pair] = Field(
        default_factory=lambda: list(STANDARD_PAIRS), min_length=1, max_length=24
    )


class StatsConfig(Params):
    design: Literal["within_condition", "paired_visit", "between_group"]
    levels: tuple[str, str]
    feature: Feature = "compute_psd"
    band: Band | None = "Alpha"
    extra_bands: list[Band] = Field(default_factory=list, max_length=4)
    channels: list[str] = Field(default_factory=list, max_length=64)
    outcome: str | None = Field(
        None,
        max_length=64,
        description="Exact result metric when the feature exposes several outcomes",
    )

    @model_validator(mode="after")
    def check(self):
        if not all(s.strip() for s in self.levels) or self.levels[0] == self.levels[1]:
            raise ValueError("必须指定两个不同且非空的比较对象")
        if self.extra_bands and (
            self.band is None
            or self.band in self.extra_bands
            or len(set(self.extra_bands)) != len(self.extra_bands)
        ):
            raise ValueError("附加频段需要与主频段不同且互不重复")
        return self


class PipelineConfig(Params):
    quality_only: bool = False
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    protocol: ProtocolConfig | None = None
    qc: QCConfig = Field(default_factory=QCConfig)
    features: list[Feature] = Field(default_factory=list, max_length=5)
    psd: PSDConfig = Field(default_factory=PSDConfig)
    erp: ERPConfig = Field(default_factory=ERPConfig)
    timefreq: TimeFrequencyConfig = Field(
        default_factory=lambda: TimeFrequencyConfig(
            bands=["Alpha", "Beta"], channels=["C3", "C4"]
        )
    )
    connectivity: ConnectivityConfig = Field(default_factory=ConnectivityConfig)
    lateralization: LateralizationConfig = Field(default_factory=LateralizationConfig)
    statistics: StatsConfig | None = None
    fallback: bool = True


@dataclass(frozen=True)
class Contract:
    params: type[BaseModel]
    required_inputs: tuple[str, ...]
    outputs: tuple[str, ...]

    def describe(self):
        return {
            "parameters": self.params.model_json_schema(),
            "required_inputs": self.required_inputs,
            "outputs": self.outputs,
        }


FEATURE_CONTRACTS = {
    "compute_psd": Contract(
        PSDConfig,
        (
            "valid continuous or segmented EEG",
            "frequency resolution",
            "1–45 Hz denominator",
        ),
        ("PSD", "absolute", "relative"),
    ),
    "compute_erp": Contract(
        ERPConfig,
        ("event_locked", "actual events", "baseline_window", "min_valid_trials"),
        ("ERP waveform", "peak_amplitude_uv", "peak_latency_ms",
         "selected-lead RMS waveform and peak when at least two leads are available"),
    ),
    "compute_timefreq_erd_ers": Contract(
        TimeFrequencyConfig,
        (
            "event_locked",
            "actual events",
            "baseline_window",
            "spectral support within both windows",
            "min_valid_trials",
        ),
        ("baseline-normalized time-frequency power", "erd_ers_percent"),
    ),
    "compute_connectivity": Contract(
        ConnectivityConfig,
        (
            "present channel pair",
            "distinct labels",
            "minimum valid seconds",
            "minimum independent blocks",
        ),
        ("coherence / PLV / wPLI per pair and band",),
    ),
    "compute_lateralization": Contract(
        LateralizationConfig,
        ("at least one declared left-right pair", "valid Welch spectrum"),
        ("pairwise BSI or signed LI",),
    ),
}

TOOL_CONTRACTS = {
    "ingest_recording": Contract(
        IngestConfig,
        (
            "readable BDF, EDF, BrainVision, HS Stroke MAT or Wang EEG MAT",
            "catalog recording ID",
            "known electrical unit",
        ),
        ("CanonicalEEG",),
    ),
    "preprocess": Contract(
        QCConfig,
        (
            "canonical EEG",
            "valid Nyquist limits",
            "reference or montage channels when selected",
        ),
        ("preprocessed continuous EEG", "channel audit", "raw_signal_quality per EEG lead"),
    ),
    "epoch_recording": Contract(
        ProtocolConfig,
        (
            "canonical EEG and sampling grid",
            "declared exact labels for event modes",
            "windows within the record",
        ),
        ("segments", "exclusion reasons"),
    ),
    "audit_epochs": Contract(
        QCConfig,
        ("proposed segments", "preprocessed EEG plus typed EOG channels"),
        ("retained segments", "QC audit"),
    ),
    **FEATURE_CONTRACTS,
    "clinical_statistics": Contract(
        StatsConfig,
        (
            "subject IDs",
            "one metric definition",
            "two verified comparison levels",
            "matching subjects for paired tests",
        ),
        ("subject counts", "effect size", "95% CI", "subject-level plot"),
    ),
}
