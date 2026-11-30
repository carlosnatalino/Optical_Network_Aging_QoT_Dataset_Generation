from __future__ import annotations

import numpy as np
import pytest
from optical_networking_gym.envs import OpticalEnv

from qot_aging.aging import (
    KIND_AMPLIFIER_REPLACEMENT,
    KIND_ATTENUATION,
    KIND_NOISE_FIGURE,
    AgingModel,
    AmplifierMaintenance,
)

from .conftest import make_env


def _model(seed: int = 0, **overrides) -> AgingModel:
    params = {
        "attenuation_increase_db": (0.01, 0.05),
        "noise_figure_increase_db": (0.02, 0.05),
        "max_noise_figure_db": 5.5,
        **overrides,
    }
    return AgingModel(rng=np.random.default_rng(seed), **params)


def _age(env: OpticalEnv, model: AgingModel, times: int) -> list:
    events = []
    for index in range(times):
        events.extend(model.age(env, request_index=index, cycle=1))
    return events


def test_aging_is_reproducible() -> None:
    first = _age(make_env(), _model(3), 50)
    second = _age(make_env(), _model(3), 50)
    assert first == second


def test_events_follow_the_aging_model(env: OpticalEnv) -> None:
    events = _age(env, _model(), 200)
    topology = env.simulator.topology
    attenuation = [e for e in events if e.kind == KIND_ATTENUATION]
    noise = [e for e in events if e.kind == KIND_NOISE_FIGURE]
    assert len(attenuation) == len(noise) == 200
    for event in attenuation:
        length = topology.links[event.link_id].spans[event.span_index].length_km
        increase_db = (event.value_after - event.value_before) * length
        assert 0.01 - 1e-9 <= increase_db <= 0.05 + 1e-9
    for event in noise:
        assert 0.02 - 1e-9 <= event.value_after - event.value_before <= 0.05 + 1e-9
    # The environment holds the accumulated aging.
    span = topology.links[noise[-1].link_id].spans[noise[-1].span_index]
    assert span.noise_figure_db >= noise[-1].value_after - 1e-12


def test_amplifiers_at_the_maximum_noise_figure_do_not_age(env: OpticalEnv) -> None:
    events = _age(env, _model(max_noise_figure_db=4.5), 20)  # the initial NF is 4.5 dB
    noise = [e for e in events if e.kind == KIND_NOISE_FIGURE]
    assert noise and not any(e.applied for e in noise)
    assert all(
        span.noise_figure_db == 4.5 for link in env.simulator.topology.links for span in link.spans
    )


def test_noise_figure_is_capped(env: OpticalEnv) -> None:
    events = _age(env, _model(noise_figure_increase_db=(0.4, 0.4), max_noise_figure_db=4.7), 300)
    assert max(e.value_after for e in events if e.kind == KIND_NOISE_FIGURE) == pytest.approx(4.7)


def test_maintenance_replaces_only_worn_amplifiers(env: OpticalEnv) -> None:
    aging = _model(noise_figure_increase_db=(0.4, 0.4), max_noise_figure_db=4.9)
    aged = _age(env, aging, 30)
    worn = {(e.link_id, e.span_index) for e in aged if e.kind == KIND_NOISE_FIGURE and e.applied}
    attenuation_before = [
        span.attenuation_db_per_km for link in env.simulator.topology.links for span in link.spans
    ]
    maintenance = AmplifierMaintenance(threshold_db=4.9, replacement_db=4.5)
    events = maintenance.maintain(env, request_index=30, cycle=1)
    assert worn and {(e.link_id, e.span_index) for e in events} == worn
    assert all(e.kind == KIND_AMPLIFIER_REPLACEMENT for e in events)
    assert all(e.value_before == pytest.approx(4.9) and e.value_after == 4.5 for e in events)
    spans = [span for link in env.simulator.topology.links for span in link.spans]
    assert all(span.noise_figure_db == 4.5 for span in spans)
    assert [span.attenuation_db_per_km for span in spans] == attenuation_before
    assert maintenance.maintain(env, request_index=31, cycle=1) == []


def test_aging_lowers_the_gsnr_of_routes_through_the_aged_span() -> None:
    aged, pristine = make_env(), make_env()
    events = _model(attenuation_increase_db=(3.0, 3.0), noise_figure_increase_db=(1.0, 1.0)).age(
        aged, request_index=0, cycle=1
    )
    link_id = events[0].link_id
    path = next(p for p in aged.simulator.topology.paths if link_id in p.link_ids)
    modulation = aged.simulator.config.modulations[0]

    def gsnr(env: OpticalEnv) -> float:
        simulator = env.simulator
        return simulator.qot_engine.summarize_candidate_at(
            state=simulator.state,
            service_id=simulator.current_request.service_id,
            path=path,
            modulation=modulation,
            service_slot_start=0,
            service_num_slots=4,
        ).osnr

    assert gsnr(aged) < gsnr(pristine) - 0.1
