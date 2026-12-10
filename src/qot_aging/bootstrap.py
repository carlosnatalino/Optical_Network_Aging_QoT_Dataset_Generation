"""Shared setup for ``generate`` and ``calibrate``: env, seeds, aging, policies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from optical_networking_gym.envs import OpticalEnv

from .aging import AgingModel, AmplifierMaintenance
from .config import CalibrationConfig, DatasetConfig
from .network import build_env
from .policies import RMSAPolicy, make_shortest_path_policy, random_available_path
from .runner import StreamRunner


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """Environment and RNGs ready for a continuous request stream."""

    env: OpticalEnv
    aging: AgingModel
    maintenance: AmplifierMaintenance | None  # None when maintenance_interval is 0
    random_policy: RMSAPolicy
    shortest_policy: RMSAPolicy
    runner: StreamRunner
    total_arrivals: int


def prepare_run(cfg: DatasetConfig | CalibrationConfig) -> PreparedRun:
    """Build the env, reset it, and derive aging / policy RNGs from ``cfg.seed``."""
    total_arrivals = cfg.total_episodes * cfg.episode_length
    env = build_env(cfg, total_arrivals)
    env.reset(seed=cfg.seed)
    aging_seed, policy_seed = np.random.SeedSequence(cfg.seed).spawn(2)
    aging = AgingModel(
        attenuation_increase_db=cfg.aging_attenuation_increase_db,
        noise_figure_increase_db=cfg.aging_noise_figure_increase_db,
        max_noise_figure_db=cfg.aging_max_noise_figure_db,
        rng=np.random.default_rng(aging_seed),
    )
    maintenance = (
        AmplifierMaintenance(
            threshold_db=cfg.maintenance_noise_figure_threshold_db,
            replacement_db=cfg.maintenance_replacement_noise_figure_db,
        )
        if cfg.maintenance_interval
        else None
    )
    return PreparedRun(
        env=env,
        aging=aging,
        maintenance=maintenance,
        random_policy=random_available_path(
            np.random.default_rng(policy_seed), cfg.qot_extra_slots
        ),
        shortest_policy=make_shortest_path_policy(cfg.qot_extra_slots),
        runner=StreamRunner(env, cfg.episode_length, total_arrivals),
        total_arrivals=total_arrivals,
    )
