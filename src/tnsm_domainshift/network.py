"""Environment of the study: the gym's ``jocn_benchmark`` physical layer.

80 km spans, 0.2 dB/km, 4.5 dB noise figure, k = 5 shortest paths, 320 slots
of 12.5 GHz, bit rates {10, 40, 100, 400} Gb/s, six formats with SD-FEC GSNR
thresholds, a mean holding time of 10,800, and NLI with the cross-channel
interference of the established lightpaths; launch power, load, margin and
topology come from the run configuration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from optical_networking_gym import MaskMode, ScenarioConfig, build_scenario
from optical_networking_gym.defaults import resolve_topology
from optical_networking_gym.envs import OpticalEnv
from optical_networking_gym.network.topology import TopologyModel

from .config import SimulationConfig

SCENARIO_PRESET = "jocn_benchmark"


def build_scenario_config(cfg: SimulationConfig, total_arrivals: int) -> ScenarioConfig:
    """Scenario of one continuous stream of ``total_arrivals`` requests.

    The QoT is not swept over every start slot (``RESOURCE_ONLY``): the
    heuristics of :mod:`.policies` evaluate it at the first-fit slot only.
    Observations, masks and the fragmentation
    metrics of the request analysis are not needed (``analysis_detail``).
    The gym keeps at most ``request_buffer_limit`` (default 8) analyses.
    """
    return build_scenario(
        SCENARIO_PRESET,
        scenario_id=f"tnsm_aging_{cfg.topology_name}_load_{cfg.load:g}",
        topology_id=cfg.topology_name,
        load=float(cfg.load),
        launch_power_dbm=float(cfg.launch_power_dbm),
        margin=float(cfg.qot_margin_db),
        seed=int(cfg.seed),
        episode_length=int(total_arrivals),
        mask_mode=MaskMode.RESOURCE_ONLY,
        enable_observation=False,
        enable_action_mask=False,
        analysis_detail="resources",
        modulations_to_consider=6,
    )


def topology_file(scenario: ScenarioConfig) -> Path:
    return Path(resolve_topology(scenario.topology_id))


def build_topology(scenario: ScenarioConfig) -> TopologyModel:
    return TopologyModel.from_file(
        topology_file(scenario),
        topology_id=scenario.topology_id,
        k_paths=scenario.k_paths,
        max_span_length_km=scenario.max_span_length_km,
        default_attenuation_db_per_km=scenario.default_attenuation_db_per_km,
        default_noise_figure_db=scenario.default_noise_figure_db,
    )


def build_env(cfg: SimulationConfig, total_arrivals: int) -> OpticalEnv:
    """Environment of the run; call ``reset(seed=cfg.seed)`` once before use."""
    scenario = build_scenario_config(cfg, total_arrivals)
    return OpticalEnv(scenario, build_topology(scenario), episode_length=total_arrivals)


def node_degrees(topology: TopologyModel) -> np.ndarray:
    """Number of links of every node."""
    endpoints = [
        index for link in topology.links for index in (link.source_index, link.target_index)
    ]
    return np.bincount(np.asarray(endpoints, dtype=np.intp), minlength=topology.node_count)
