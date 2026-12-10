from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from optical_networking_gym.envs import OpticalEnv

from qot_aging.config import DatasetConfig
from qot_aging.network import build_env
from qot_aging.policies import make_shortest_path_policy

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "dataset"
TNSM_2026_SHORT_DIR = CONFIG_DIR / "tnsm_2026_short"
TNSM_2026_LONG_DIR = CONFIG_DIR / "tnsm_2026_long"
SMOKE_CONFIG = CONFIG_DIR / "generate_dataset_smoke.yml"


def make_env(arrivals: int = 2_000, **overrides: Any) -> OpticalEnv:
    cfg = DatasetConfig.model_validate({"episode_length": 100, **overrides})
    env = build_env(cfg, arrivals)
    env.reset(seed=cfg.seed)
    return env


def advance(env: OpticalEnv, arrivals: int) -> None:
    """Serve ``arrivals`` requests with the shortest-path heuristic."""
    for _ in range(arrivals):
        env.step(make_shortest_path_policy()(env).action)


@pytest.fixture
def env() -> OpticalEnv:
    return make_env()
