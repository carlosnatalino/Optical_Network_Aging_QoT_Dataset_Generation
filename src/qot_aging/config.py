"""Run configurations, read from YAML/JSON files and overridden from the CLI.

``DatasetConfig`` holds the parameters of ``generate`` and ``CalibrationConfig``
those of ``calibrate``. Unknown keys are rejected, so a misspelt key fails
instead of being silently ignored.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


class SimulationConfig(BaseModel):
    """Network, traffic and aging parameters shared by both commands."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = Field(0, ge=0, description="Seed of the traffic, aging and random-path RNGs.")
    topology_name: str = Field(
        "nobel-eu", description="Topology of the gym (nobel-eu, germany50, ...)."
    )
    load: float = Field(140, gt=0, description="Offered load (Erlang).")
    episode_length: int = Field(1000, gt=0, description="Arrivals per (logical) episode.")
    aging_interval: int = Field(
        100,
        gt=0,
        description="During aging, the network ages at every arrival whose index is a multiple of it.",
    )
    launch_power_dbm: float = Field(0.0, description="Launch power per channel (dBm).")
    qot_margin_db: float = Field(
        2.0,
        ge=0,
        description="GSNR margin over the format threshold required to accept a lightpath (dB).",
    )
    qot_extra_slots: int = Field(
        2,
        ge=0,
        description="The QoT check evaluates a channel this many slots wider than the lightpath "
        "(same first slot): 2 covers the lightpath and two guard slots, which lowers the GSNR "
        "by 0.3-1.1 dB; 0 evaluates the lightpath itself.",
    )
    aging_attenuation_increase_db: tuple[float, float] = Field(
        (0.01, 0.05),
        description="Range of the uniform increase of the total fibre loss of one span per aging event (dB).",
    )
    aging_noise_figure_increase_db: tuple[float, float] = Field(
        (0.02, 0.05),
        description="Range of the uniform increase of the noise figure of one amplifier per aging event (dB).",
    )
    aging_max_noise_figure_db: float = Field(
        5.5, gt=0, description="Noise figure above which an amplifier no longer ages (dB)."
    )

    @model_validator(mode="after")
    def _check_ranges(self) -> Self:
        for name in ("aging_attenuation_increase_db", "aging_noise_figure_increase_db"):
            low, high = getattr(self, name)
            if not 0 <= low <= high:
                raise ValueError(f"{name} must satisfy 0 <= low <= high, got {(low, high)}")
        return self


class DatasetConfig(SimulationConfig):
    """Parameters of ``generate``."""

    num_episodes_bol_saturation: int = Field(
        10, ge=0, description="BoL episodes that load the network."
    )
    num_episodes_bol_capture: int = Field(
        200, gt=0, description="BoL episodes whose lightpaths are recorded."
    )
    num_episodes_aging_saturation: int = Field(
        50, ge=0, description="Episodes of each aging cycle during which the network ages."
    )
    num_episodes_aging_capture: int = Field(
        200,
        gt=0,
        description="Episodes of each aging cycle whose lightpaths are recorded (no aging).",
    )
    aging_cycles: int = Field(
        1,
        ge=0,
        validation_alias=AliasChoices("aging_cycles", "num_aging_cycles"),
        description="Number of (age, capture) cycles after BoL.",
    )
    capture_warmup_episodes: int = Field(
        11,
        ge=0,
        description="First episodes of every capture phase whose samples are not flagged "
        "captured (the network is still reaching steady state after the previous phase).",
    )
    save_intermediate_datasets: bool = Field(
        True,
        description="Rewrite the dataset after every capture phase (partial file until the run ends).",
    )
    output_dir: Path = Field(Path("data/datasets"), description="Directory of the dataset files.")
    creator_name: str = ""
    institution: str = ""
    license: str = ""
    references: str = ""

    @property
    def total_episodes(self) -> int:
        return (
            self.num_episodes_bol_saturation
            + self.num_episodes_bol_capture
            + self.aging_cycles
            * (self.num_episodes_aging_saturation + self.num_episodes_aging_capture)
        )

    @property
    def file_stem(self) -> str:
        return (
            f"{self.topology_name}_{self.load:g}_"
            f"{self.num_episodes_bol_saturation}_{self.num_episodes_bol_capture}_"
            f"{self.num_episodes_aging_saturation}_{self.num_episodes_aging_capture}_"
            f"ai{self.aging_interval}_c{self.aging_cycles}_seed{self.seed}"
        )


class CalibrationConfig(SimulationConfig):
    """Parameters of ``calibrate``."""

    num_episodes_saturation_bol: int = Field(
        12, ge=0, description="BoL episodes that load the network."
    )
    num_episodes_bol: int = Field(36, gt=0, description="BoL episodes measured (row cycle 0).")
    num_episodes_aging: int = Field(
        12, gt=0, description="Episodes of each aging cycle (aging on)."
    )
    num_aging_cycles: int = Field(25, ge=0, description="Number of aging cycles (rows 1..N).")
    output_dir: Path = Field(Path("data/calibration"), description="Directory of the CSV files.")

    @property
    def total_episodes(self) -> int:
        return (
            self.num_episodes_saturation_bol
            + self.num_episodes_bol
            + self.num_aging_cycles * self.num_episodes_aging
        )

    @property
    def file_stem(self) -> str:
        return (
            f"{self.topology_name}_{self.load:g}_s{self.episode_length}_"
            f"ai{self.aging_interval}_seed{self.seed}"
        )


def read_config_file(path: str | Path) -> dict[str, Any]:
    """Read a YAML (``.yml``/``.yaml``) or JSON configuration file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yml", ".yaml"):
        data = yaml.safe_load(text)
    elif path.suffix == ".json":
        data = json.loads(text)
    else:
        raise ValueError(f"configuration file must be YAML or JSON: {path}")
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"configuration file must hold a mapping: {path}")
    return data


def load_config[T: BaseModel](
    model: type[T], path: str | Path | None = None, overrides: Mapping[str, Any] | None = None
) -> T:
    """Validate the file values updated with the non-``None`` overrides."""
    values = read_config_file(path) if path is not None else {}
    values.update({key: value for key, value in (overrides or {}).items() if value is not None})
    return model.model_validate(values)
