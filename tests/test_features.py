from __future__ import annotations

import numpy as np
import pytest

from tnsm_domainshift.features import SampleRecorder
from tnsm_domainshift.network import node_degrees
from tnsm_domainshift.policies import shortest_available_path

from .conftest import advance, make_env


def test_a_sample_describes_the_network_before_provisioning() -> None:
    env = make_env()
    advance(env, 800)
    simulator = env.simulator
    recorder = SampleRecorder(node_degrees(simulator.topology))
    policy = shortest_available_path()
    decision = policy(env)
    while not decision.accepted or decision.path is None or decision.path.hops < 2:
        env.step(decision.action)
        decision = policy(env)
    request = simulator.current_request
    state = simulator.state
    path = decision.path
    hops = (
        path.link_ids
        if path.node_indices[0] == request.source_id
        else tuple(reversed(path.link_ids))
    )
    expected_rows = sum(len(state.link_active_service_ids[link]) for link in hops)

    recorder.record(env, decision, cycle=0, episode=8, phase=1, captured=True)
    sample = {name: values[0] for name, values in recorder.sample_arrays().items()}
    coprop = recorder.copropagating_arrays()

    assert sample["request_index"] == request.request_index
    assert sample["arrival_time"] == request.arrival_time
    assert sample["active_lightpaths"] == len(state.active_services_by_id)
    assert (sample["sample_phase"], sample["captured"]) == (1, 1)
    assert sample["route_hops"] == len(hops)
    assert sample["copropagating_count"] == expected_rows == coprop["copropagating_sample"].size
    # Rows follow the route from the source, and the first link leaves the source.
    first_link = simulator.topology.links[int(coprop["copropagating_link"][0])]
    assert request.source_id in (first_link.source_index, first_link.target_index)
    assert list(dict.fromkeys(coprop["copropagating_link"].tolist())) == [
        link for link in hops if state.link_active_service_ids[link]
    ]
    assert sample["frequency_code"] == 2 * decision.slot_start + decision.num_slots + 2
    assert sample["gsnr_margin_db"] == decision.gsnr_db - decision.modulation.minimum_osnr

    # Lightpath slots count as used and guard slots as free,
    # before the new lightpath is provisioned.
    used = np.array(
        [
            sum(
                state.active_services_by_id[i].service_num_slots
                for i in state.link_active_service_ids[link]
            )
            for link in hops
        ]
    )
    free = 1 - used / state.slot_allocation.shape[1]
    assert sample["route_free_slot_ratio_mean"] == pytest.approx(free.mean())
    assert sample["route_free_slot_ratio_min"] == pytest.approx(free.min())
    assert sample["route_free_slot_ratio_std"] == pytest.approx(free.std(), abs=1e-7)

    env.step(decision.action)
    recorder.set_lightpath_gsnr(env.simulator.last_transition.osnr)
    lightpath_gsnr = recorder.sample_arrays()["lightpath_gsnr_db"][0]
    assert np.isfinite(lightpath_gsnr) and lightpath_gsnr != sample["gsnr_db"]  # narrower channel
