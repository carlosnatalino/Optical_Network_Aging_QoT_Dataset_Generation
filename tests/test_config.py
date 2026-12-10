from __future__ import annotations

import shlex
from pathlib import Path

import pytest
from pydantic import ValidationError

from qot_aging.cli import _config_overrides, build_parser
from qot_aging.config import CalibrationConfig, DatasetConfig, load_config

from .conftest import CONFIG_DIR, SMOKE_CONFIG, TNSM_2026_LONG_DIR, TNSM_2026_SHORT_DIR

ROOT_DATASET_CONFIGS = sorted(
    p for p in CONFIG_DIR.glob("generate_dataset_*.yml") if p != SMOKE_CONFIG
)
TNSM_2026_SHORT_CONFIGS = sorted(TNSM_2026_SHORT_DIR.glob("generate_dataset_*.yml"))
TNSM_2026_LONG_CONFIGS = sorted(TNSM_2026_LONG_DIR.glob("generate_dataset_*.yml"))


@pytest.mark.parametrize("path", ROOT_DATASET_CONFIGS, ids=lambda p: p.stem)
def test_dataset_configs_load(path: Path) -> None:
    cfg = load_config(DatasetConfig, path)
    assert cfg.aging_cycles == 1
    assert cfg.episode_length == 1000


@pytest.mark.parametrize("path", TNSM_2026_SHORT_CONFIGS, ids=lambda p: p.stem)
def test_tnsm_2026_short_configs_load(path: Path) -> None:
    cfg = load_config(DatasetConfig, path)
    assert cfg.aging_cycles == 1
    assert cfg.episode_length == 1000
    assert cfg.bol_saturation_episodes == 10
    assert cfg.bol_capture_episodes == 200
    assert cfg.aging_saturation_episodes == 50
    assert cfg.aging_capture_episodes == 200
    assert cfg.maintenance_interval == 0
    assert cfg.output_dir == Path("data/datasets/tnsm_2026_short")


@pytest.mark.parametrize("path", TNSM_2026_LONG_CONFIGS, ids=lambda p: p.stem)
def test_tnsm_2026_long_configs_load(path: Path) -> None:
    cfg = load_config(DatasetConfig, path)
    assert cfg.aging_cycles == 40
    assert cfg.maintenance_interval == 1000
    assert cfg.episode_length == 1000
    assert cfg.bol_saturation_episodes == 10
    assert cfg.bol_capture_episodes == 200
    assert cfg.aging_saturation_episodes == 50
    assert cfg.aging_capture_episodes == 200
    assert cfg.output_dir == Path("data/datasets/tnsm_2026_long")
    assert cfg.aging_interval in (80, 100, 120)
    assert "_mi1000_" in cfg.file_stem
    assert "_c40_" in cfg.file_stem


def test_a_capture_shorter_than_the_burn_in_is_allowed() -> None:
    # Capture shorter than burn-in: every sample is recorded, none flagged captured.
    cfg = load_config(
        DatasetConfig,
        CONFIG_DIR / "generate_dataset_nobel_eu_140_small.yml",
        {"capture_burn_in_episodes": 11},
    )
    assert cfg.bol_capture_episodes < cfg.capture_burn_in_episodes


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate({"not_a_real_field": 3})


def test_aging_ranges_are_validated() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate({"aging_noise_figure_increase_db": (0.5, 0.1)})


def test_maintenance_parameters_are_validated() -> None:
    with pytest.raises(ValidationError):  # replacement not below the threshold
        DatasetConfig.model_validate(
            {"maintenance_interval": 1000, "maintenance_replacement_noise_figure_db": 5.5}
        )
    with pytest.raises(ValidationError):  # threshold never reached by aging
        DatasetConfig.model_validate(
            {"maintenance_interval": 1000, "maintenance_noise_figure_threshold_db": 6.0}
        )
    # Disabled maintenance does not constrain its parameters.
    DatasetConfig.model_validate({"maintenance_noise_figure_threshold_db": 6.0})


def test_cli_overrides_win_over_the_file() -> None:
    args = build_parser().parse_args(
        shlex.split(f"generate --config {SMOKE_CONFIG} -bsat 3 -acyc 4 -l 160 -t germany50")
    )
    cfg = load_config(DatasetConfig, args.config[0], _config_overrides(args))
    assert cfg.bol_saturation_episodes == 3
    assert cfg.aging_cycles == 4
    assert cfg.load == 160
    assert cfg.topology_name == "germany50"
    assert cfg.bol_capture_episodes == 13  # from the file


def test_calibration_flags() -> None:
    args = build_parser().parse_args(
        shlex.split("calibrate -t nobel-eu -l 140 -s 1000 -ai 10 -bsat 10 -bcap 1 -asat 1 -acyc 60")
    )
    cfg = load_config(CalibrationConfig, None, _config_overrides(args))
    assert cfg.bol_saturation_episodes == 10
    assert (cfg.bol_capture_episodes, cfg.aging_saturation_episodes) == (1, 1)
    assert (cfg.aging_cycles, cfg.aging_interval, cfg.episode_length) == (60, 10, 1000)
    assert cfg.total_episodes == 71


def test_file_names_identify_the_run() -> None:
    study = TNSM_2026_SHORT_DIR / "generate_dataset_nobel_eu_140.yml"
    cfg = load_config(DatasetConfig, study)
    assert cfg.file_stem == "nobel-eu_140_10_200_50_200_ai100_c1_seed0"
    args = build_parser().parse_args(shlex.split("generate -mi 1000"))
    cfg = load_config(DatasetConfig, study, _config_overrides(args))
    assert cfg.file_stem == "nobel-eu_140_10_200_50_200_ai100_mi1000_c1_seed0"
    long_study = TNSM_2026_LONG_DIR / "generate_dataset_nobel_eu_140.yml"
    long_cfg = load_config(DatasetConfig, long_study)
    assert long_cfg.file_stem == "nobel-eu_140_10_200_50_200_ai100_mi1000_c40_seed0"
    calibration = CalibrationConfig.model_validate({"maintenance_interval": 500})
    assert calibration.file_stem == "nobel-eu_140_s1000_ai100_mi500_seed0"
