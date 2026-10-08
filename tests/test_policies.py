from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest
from optical_networking_gym.envs import OpticalEnv

from tnsm_domainshift.policies import (
    first_fit_best_modulation,
    random_available_path,
    shortest_available_path,
)

from .conftest import advance, make_env


@pytest.mark.parametrize("extra", [0, 2])
def test_empty_network_uses_the_shortest_path_and_the_best_feasible_format(
    env: OpticalEnv, extra: int
) -> None:
    decision = shortest_available_path(extra)(env)
    assert decision.accepted
    assert decision.path_index == 0
    assert decision.slot_start == 0
    assert decision.modulation is not None
    margin = env.simulator.config.margin
    assert decision.gsnr_db >= decision.modulation.minimum_osnr + margin
    # Every more efficient format fails the QoT at its first-fit slot.
    simulator = env.simulator
    analysis = simulator.current_analysis
    request = simulator.current_request
    assert analysis is not None and request is not None
    for offset, index in enumerate(analysis.modulation_indices):
        modulation = simulator.config.modulations[index]
        if modulation.spectral_efficiency <= decision.modulation.spectral_efficiency:
            continue
        qot = simulator.qot_engine.summarize_candidate_at(
            state=simulator.state,
            service_id=request.service_id,
            path=analysis.paths[0],
            modulation=modulation,
            service_slot_start=0,
            service_num_slots=int(analysis.required_slots_by_path_mod[0, offset]) + extra,
        )
        assert not qot.meets_threshold


def test_the_decision_is_applied_by_the_environment(env: OpticalEnv) -> None:
    decision = shortest_available_path(0)(env)
    env.step(decision.action)
    transition = env.simulator.last_transition
    assert transition is not None and transition.accepted
    service = env.simulator.state.active_services_by_id[transition.request.service_id]
    assert service.service_slot_start == decision.slot_start
    assert service.service_num_slots == decision.num_slots
    assert np.isclose(service.osnr, decision.gsnr_db)


def test_an_unreachable_margin_blocks_by_qot() -> None:
    env = make_env(qot_margin_db=100.0)
    decision = shortest_available_path()(env)
    assert not decision.accepted
    assert decision.blocked_reason == "qot"
    assert decision.action == env.action_space.n - 1


def test_no_free_block_blocks_by_resources(env: OpticalEnv, monkeypatch) -> None:
    context = env.simulator.heuristic_context()
    analysis = copy.copy(context.analysis)
    analysis.resource_valid_starts = np.zeros_like(analysis.resource_valid_starts)
    full = dataclasses.replace(context, analysis=analysis)
    monkeypatch.setattr(env.simulator, "heuristic_context", lambda: full)
    decision = first_fit_best_modulation(env, range(len(analysis.paths)))
    assert decision.blocked_reason == "resources"


def test_the_qot_check_can_cover_guard_slots(env: OpticalEnv) -> None:
    wide, own = shortest_available_path(2)(env), shortest_available_path(0)(env)
    assert wide.qot_num_slots == wide.num_slots + 2 and own.qot_num_slots == own.num_slots
    if (wide.path_index, wide.modulation_index) == (own.path_index, own.modulation_index):
        assert wide.gsnr_db < own.gsnr_db
    else:  # the wider channel needed a more robust format
        assert wide.modulation.spectral_efficiency < own.modulation.spectral_efficiency


def test_random_order_is_reproducible() -> None:
    def run() -> list[tuple[int, int]]:
        env = make_env()
        policy = random_available_path(np.random.default_rng(7))
        out = []
        for _ in range(300):
            decision = policy(env)
            out.append((decision.path_index, decision.slot_start))
            env.step(decision.action)
        return out

    first = run()
    assert first == run()
    assert len({path for path, _ in first}) > 1


def test_loaded_network_still_serves_requests() -> None:
    env = make_env()
    advance(env, 1_000)
    assert len(env.simulator.state.active_services_by_id) > 50


def test_the_gym_keeps_a_bounded_number_of_request_analyses() -> None:
    env = make_env()
    advance(env, 500)
    engine = env.simulator.analysis_engine
    assert env.simulator.config.analysis_detail == "resources"
    assert 0 < engine.cache_size <= env.simulator.config.request_buffer_limit
