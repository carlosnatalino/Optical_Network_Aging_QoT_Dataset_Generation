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
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SimulationConfig(BaseModel):
    """Network, traffic and aging parameters shared by both commands."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = Field(0, ge=0, description="Seed of the traffic, aging and random-path RNGs.")
    topology_name: str = Field(
        "nobel-eu", description="Topology of the gym (nobel-eu, germany50, ...)."
    )
    load: float = Field(140, gt=0, description="Offered load (Erlang).")
    episode_length: int = Field(1000, gt=0, description="Number of arrivals in one episode.")
    aging_interval: int = Field(
        100,
        gt=0,
        description="Age when request index is a multiple of it (aging phases only).",
    )
    launch_power_dbm: float = Field(0.0, description="Launch power per channel (dBm).")
    qot_margin_db: float = Field(
        2.0,
        ge=0,
        description="Extra GSNR (dB) required above the format threshold.",
    )
    qot_extra_slots: int = Field(
        2,
        ge=0,
        description="Extra spectrum slots in the QoT check beyond the lightpath (2: two guards; 0: lightpath only).",
    )
    aging_attenuation_increase_db: tuple[float, float] = Field(
        (0.01, 0.05),
        description="Uniform (low, hight) increase of one span's total fibreloss per aging event (dB).",
    )
    aging_noise_figure_increase_db: tuple[float, float] = Field(
        (0.02, 0.05),
        description="Uniform (low, high) increase of one amplifier NF per aging event (dB).",
    )
    aging_max_noise_figure_db: float = Field(
        5.5, gt=0, description="Noise figure above which an amplifier no longer ages (dB)."
    )
    maintenance_interval: int = Field(
        0,
        ge=0,
        description="Replace worn amplifiers when request index is a multiple of it "
        "(aging phases only); 0 disables maintenance.",
    )
    maintenance_noise_figure_threshold_db: float = Field(
        5.5,
        gt=0,
        description="Noise figure at or above which maintenance replaces an amplifier (dB).",
    )
    maintenance_replacement_noise_figure_db: float = Field(
        4.5, gt=0, description="Noise figure of a replaced amplifier (dB)."
    )

    @model_validator(mode="after")
    def _check_ranges(self) -> Self:
        for name in ("aging_attenuation_increase_db", "aging_noise_figure_increase_db"):
            low, high = getattr(self, name)
            if not 0 <= low <= high:
                raise ValueError(f"{name} must satisfy 0 <= low <= high, got {(low, high)}")
        if self.maintenance_interval:
            threshold = self.maintenance_noise_figure_threshold_db
            if not self.maintenance_replacement_noise_figure_db < threshold:
                raise ValueError(
                    "maintenance_replacement_noise_figure_db must be below "
                    "maintenance_noise_figure_threshold_db"
                )
            if threshold > self.aging_max_noise_figure_db:
                raise ValueError(
                    "maintenance_noise_figure_threshold_db must not exceed "
                    "aging_max_noise_figure_db, or no amplifier is ever replaced"
                )
        return self

    @property
    def maintenance_suffix(self) -> str:
        return f"_mi{self.maintenance_interval}" if self.maintenance_interval else ""


class DatasetConfig(SimulationConfig):
    """Parameters of ``generate``."""

    bol_saturation_episodes: int = Field(
        10,
        ge=0,
        description="BoL saturation phase: load the network (random-path heuristic).",
    )
    bol_capture_episodes: int = Field(
        200,
        gt=0,
        description="BoL capture phase: record lightpaths (shortest-path heuristic).",
    )
    aging_saturation_episodes: int = Field(
        50,
        ge=0,
        description="Aging saturation phase of each cycle: network ages (events on).",
    )
    aging_capture_episodes: int = Field(
        200,
        gt=0,
        description="Aging capture phase of each cycle: record lightpaths (no aging).",
    )
    aging_cycles: int = Field(
        1,
        ge=0,
        description="Number of (saturation, capture) cycles after BoL.",
    )
    capture_burn_in_episodes: int = Field(
        11,
        ge=0,
        description="Inside each capture phase, first episodes kept with captured=0 "
        "(transient after the previous phase); later episodes get captured=1.",
    )
    save_intermediate_datasets: bool = Field(
        False,
        description="Rewrite the dataset after every capture phase (partial file until the run ends).",
    )
    output_dir: Path = Field(Path("data/datasets"), description="Directory of the dataset files.")
    creator_name: str = "Carlos Natalino, Piotr Lechowicz"
    institution: str = "Chalmers University of Technology"
    license: str = "GPL-3.0-or-later"
    references: str = ""

    @property
    def total_episodes(self) -> int:
        return (
            self.bol_saturation_episodes
            + self.bol_capture_episodes
            + self.aging_cycles * (self.aging_saturation_episodes + self.aging_capture_episodes)
        )

    @property
    def file_stem(self) -> str:
        return (
            f"{self.topology_name}_{self.load:g}_"
            f"{self.bol_saturation_episodes}_{self.bol_capture_episodes}_"
            f"{self.aging_saturation_episodes}_{self.aging_capture_episodes}_"
            f"ai{self.aging_interval}{self.maintenance_suffix}_c{self.aging_cycles}_seed{self.seed}"
        )


class CalibrationConfig(SimulationConfig):
    """Parameters of ``calibrate``."""

    bol_saturation_episodes: int = Field(
        12,
        ge=0,
        description="BoL saturation phase: load the network (random-path heuristic).",
    )
    bol_capture_episodes: int = Field(
        36,
        gt=0,
        description="BoL measured episodes (row cycle 0).",
    )
    aging_saturation_episodes: int = Field(
        12,
        gt=0,
        description="Episodes of each aging cycle (aging on).",
    )
    aging_cycles: int = Field(
        25,
        ge=0,
        description="Number of aging cycles (rows 1..N).",
    )
    output_dir: Path = Field(Path("data/calibration"), description="Directory of the CSV files.")

    @property
    def total_episodes(self) -> int:
        return (
            self.bol_saturation_episodes
            + self.bol_capture_episodes
            + self.aging_cycles * self.aging_saturation_episodes
        )

    @property
    def file_stem(self) -> str:
        return (
            f"{self.topology_name}_{self.load:g}_s{self.episode_length}_"
            f"ai{self.aging_interval}{self.maintenance_suffix}_seed{self.seed}"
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
