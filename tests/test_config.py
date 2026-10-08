from __future__ import annotations

import shlex
from pathlib import Path

import pytest
from pydantic import ValidationError

from tnsm_domainshift.cli import _overrides, build_parser
from tnsm_domainshift.config import CalibrationConfig, DatasetConfig, load_config

from .conftest import CONFIG_DIR, SMOKE_CONFIG

DATASET_CONFIGS = sorted(p for p in CONFIG_DIR.glob("generate_dataset_*.yml") if p != SMOKE_CONFIG)


def test_the_dataset_configs_are_all_present() -> None:
    assert len(DATASET_CONFIGS) == 9


@pytest.mark.parametrize("path", DATASET_CONFIGS, ids=lambda p: p.stem)
def test_dataset_configs_load(path: Path) -> None:
    cfg = load_config(DatasetConfig, path)
    assert cfg.aging_cycles == 1
    assert cfg.episode_length == 1000


def test_a_capture_shorter_than_the_warmup_is_allowed() -> None:
    # 10 capture episodes: every sample is recorded, and none is flagged captured.
    cfg = load_config(DatasetConfig, CONFIG_DIR / "generate_dataset_nobel_eu_140_small.yml")
    assert cfg.num_episodes_bol_capture == 10 < cfg.capture_warmup_episodes + 1


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate({"num_episodes_saturation_bol": 3})


def test_alias_of_the_number_of_cycles() -> None:
    assert DatasetConfig.model_validate({"num_aging_cycles": 3}).aging_cycles == 3
    assert DatasetConfig.model_validate({"aging_cycles": 2}).aging_cycles == 2


def test_aging_ranges_are_validated() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate({"aging_noise_figure_increase_db": (0.5, 0.1)})


def test_cli_overrides_win_over_the_file() -> None:
    args = build_parser().parse_args(
        shlex.split(f"generate --config {SMOKE_CONFIG} -esb 3 -ac 4 -l 160 -t germany50")
    )
    cfg = load_config(DatasetConfig, args.config[0], _overrides(args))
    assert cfg.num_episodes_bol_saturation == 3
    assert cfg.aging_cycles == 4
    assert cfg.load == 160
    assert cfg.topology_name == "germany50"
    assert cfg.num_episodes_bol_capture == 13  # from the file


def test_calibration_flags() -> None:
    args = build_parser().parse_args(
        shlex.split("calibrate -t nobel-eu -l 140 -s 1000 -ai 10 -esb 10 -eb 1 -ea 1 -na 60")
    )
    cfg = load_config(CalibrationConfig, None, _overrides(args))
    assert cfg.num_episodes_saturation_bol == 10
    assert (cfg.num_episodes_bol, cfg.num_episodes_aging) == (1, 1)
    assert (cfg.num_aging_cycles, cfg.aging_interval, cfg.episode_length) == (60, 10, 1000)
    assert cfg.total_episodes == 71


def test_file_names_identify_the_run() -> None:
    cfg = load_config(DatasetConfig, CONFIG_DIR / "generate_dataset_nobel_eu_140.yml")
    assert cfg.file_stem == "nobel-eu_140_10_200_50_200_ai100_c1_seed0"
