"""Features of every accepted lightpath of a run, and the blocked requests.

Every arrival is recorded: accepted requests as samples (all phases, saturation included), 
blocked requests in the ``blocked`` table. A sample is taken right before the 
lightpath is provisioned, so the network state is the one the heuristic saw:
the new lightpath is not part of the link occupancy nor of the co-propagating channels.

Columns are accumulated in typed ``array.array`` buffers: a full run records
hundreds of thousands of samples and millions of co-propagating channels.
"""

from __future__ import annotations

from array import array
from typing import Any

import numpy as np
from optical_networking_gym.envs import OpticalEnv

from .policies import RMSADecision

# Column name -> array typecode ("b" int8, "h" int16, "i" int32, "q" int64,
# "f" float32, "d" float64).
SAMPLE_COLUMNS: dict[str, str] = {
    "sample_cycle": "h",
    "sample_phase": "h",
    "request_index": "q",
    "sample_episode": "i",
    "captured": "b",
    "arrival_time": "d",
    "active_lightpaths": "i",
    "source": "h",
    "destination": "h",
    "bit_rate_gbps": "h",
    "path_id": "i",
    "route_rank": "b",
    "route_reversed": "b",
    "route_length_km": "d",
    "route_link_length_mean_km": "d",
    "route_link_length_min_km": "d",
    "route_link_length_max_km": "d",
    "route_hops": "b",
    "route_spans": "h",
    "frequency_code": "h",  # 2 * slot_start + qot_num_slots (QoT-check width); see dataset.py
    "spectral_efficiency": "b",
    "modulation_index": "b",
    "slot_start": "h",
    "num_slots": "h",
    "source_degree": "b",
    "destination_degree": "b",
    "route_free_slot_ratio_min": "f",
    "route_free_slot_ratio_max": "f",
    "route_free_slot_ratio_mean": "f",
    "route_free_slot_ratio_std": "f",
    "copropagating_count": "i",
    "gsnr_db": "d",
    "gsnr_margin_db": "d",
    "snr_ase_db": "d",
    "snr_nli_db": "d",
    "lightpath_gsnr_db": "d",
}

BLOCKED_COLUMNS: dict[str, str] = {
    "blocked_request_index": "q",
    "blocked_arrival_time": "d",
    "blocked_episode": "i",
    "blocked_phase": "h",
    "blocked_cycle": "h",
    "blocked_source": "h",
    "blocked_destination": "h",
    "blocked_bit_rate_gbps": "h",
    "blocked_reason": "b",  # BLOCKED_BY_RESOURCES or BLOCKED_BY_QOT
    "blocked_active_lightpaths": "i",
}
BLOCKED_BY_RESOURCES = 0
BLOCKED_BY_QOT = 1

COPROPAGATING_COLUMNS: dict[str, str] = {
    "copropagating_sample": "i",
    "copropagating_link": "h",
    "copropagating_frequency_code": "h", # 2 * slot_start + num_slots (lightpath only, no qot_extra)
    "copropagating_num_slots": "h",
}


class SampleRecorder:
    def __init__(self, degrees: np.ndarray) -> None:
        self.degrees = degrees
        self.samples: dict[str, array[Any]] = {
            name: array(code) for name, code in SAMPLE_COLUMNS.items()
        }
        self.copropagating: dict[str, array[Any]] = {
            name: array(code) for name, code in COPROPAGATING_COLUMNS.items()
        }
        self.blocked: dict[str, array[Any]] = {
            name: array(code) for name, code in BLOCKED_COLUMNS.items()
        }

    def __len__(self) -> int:
        return len(self.samples["request_index"])

    def record(
        self,
        env: OpticalEnv,
        decision: RMSADecision,
        *,
        cycle: int,
        episode: int,
        phase: int,
        captured: bool,
    ) -> None:
        """Record the ``decision`` for the current request (before ``step``).

        Accepted -> sample + copropagating rows (one per established channel per
        route hop from the source). Blocked -> one ``blocked`` row.
        """
        simulator = env.simulator
        state = simulator.state
        request = simulator.current_request
        if state is None or request is None:
            raise RuntimeError(
                "simulator state and current request are required to record a sample"
            )
        if not decision.accepted:
            values = {
                "blocked_request_index": request.request_index,
                "blocked_arrival_time": request.arrival_time,
                "blocked_episode": episode,
                "blocked_phase": phase,
                "blocked_cycle": cycle,
                "blocked_source": request.source_id,
                "blocked_destination": request.destination_id,
                "blocked_bit_rate_gbps": int(request.bit_rate),
                "blocked_reason": (
                    BLOCKED_BY_RESOURCES
                    if decision.blocked_reason == "resources"
                    else BLOCKED_BY_QOT
                ),
                "blocked_active_lightpaths": len(state.active_services_by_id),
            }
            for name, value in values.items():
                self.blocked[name].append(value)
            return
        topology = simulator.topology
        path = decision.path
        modulation = decision.modulation
        if path is None or modulation is None:
            raise RuntimeError("accepted decision is missing path and modulation")
        index = len(self)

        # Links in the order of travel from the request's source (the gym keeps
        # one path record per node pair, in its canonical direction).
        reversed_route = path.node_indices[0] != request.source_id
        link_ids = tuple(reversed(path.link_ids)) if reversed_route else path.link_ids
        link_index = np.asarray(link_ids, dtype=np.intp)
        lengths = topology.link_lengths_km[link_index]

        # Slots used by lightpaths on each route link. Guard slots count as
        # free (the gym marks one guard slot after every lightpath as occupied
        # in ``slot_allocation``).
        used = np.zeros(len(link_ids), dtype=np.int64)
        coprop = self.copropagating
        count = 0
        for hop, link_id in enumerate(link_ids):
            for service_id in sorted(state.link_active_service_ids[link_id]):
                service = state.active_services_by_id[service_id]
                used[hop] += service.service_num_slots
                coprop["copropagating_sample"].append(index)
                coprop["copropagating_link"].append(link_id)
                coprop["copropagating_frequency_code"].append(
                    2 * service.service_slot_start + service.service_num_slots
                )
                coprop["copropagating_num_slots"].append(service.service_num_slots)
                count += 1
        free = 1.0 - used / state.slot_allocation.shape[1]

        values = {
            "sample_cycle": cycle,
            "sample_phase": phase,
            "request_index": request.request_index,
            "sample_episode": episode,
            "captured": int(captured),
            "arrival_time": request.arrival_time,
            "active_lightpaths": len(state.active_services_by_id),
            "source": request.source_id,
            "destination": request.destination_id,
            "bit_rate_gbps": int(request.bit_rate),
            "path_id": path.id,
            "route_rank": path.k,
            "route_reversed": int(reversed_route),
            "route_length_km": path.length_km,
            "route_link_length_mean_km": float(lengths.mean()),
            "route_link_length_min_km": float(lengths.min()),
            "route_link_length_max_km": float(lengths.max()),
            "route_hops": path.hops,
            "route_spans": sum(len(topology.links[link_id].spans) for link_id in link_ids),
            "frequency_code": 2 * decision.slot_start + decision.qot_num_slots,
            "spectral_efficiency": modulation.spectral_efficiency,
            "modulation_index": decision.modulation_index,
            "slot_start": decision.slot_start,
            "num_slots": decision.num_slots,
            "source_degree": int(self.degrees[request.source_id]),
            "destination_degree": int(self.degrees[request.destination_id]),
            "route_free_slot_ratio_min": float(free.min()),
            "route_free_slot_ratio_max": float(free.max()),
            "route_free_slot_ratio_mean": float(free.mean()),
            "route_free_slot_ratio_std": float(free.std()),
            "copropagating_count": count,
            "gsnr_db": decision.gsnr_db,
            "gsnr_margin_db": decision.gsnr_db - modulation.minimum_osnr,
            "snr_ase_db": decision.snr_ase_db,
            "snr_nli_db": decision.snr_nli_db,
            "lightpath_gsnr_db": float("nan"),  # set by set_lightpath_gsnr after the step
        }
        for name, value in values.items():
            self.samples[name].append(value)

    def set_lightpath_gsnr(self, gsnr_db: float) -> None:
        """GSNR of the last recorded lightpath once provisioned (the gym's own value)."""
        self.samples["lightpath_gsnr_db"][-1] = gsnr_db

    def sample_arrays(self) -> dict[str, np.ndarray]:
        return _to_numpy(self.samples)

    def blocked_arrays(self) -> dict[str, np.ndarray]:
        return _to_numpy(self.blocked)

    def copropagating_arrays(self) -> dict[str, np.ndarray]:
        return _to_numpy(self.copropagating)


def _to_numpy(columns: dict[str, array[Any]]) -> dict[str, np.ndarray]:
    # Copies: a view would pin the buffers, and appending to them would then fail.
    return {
        name: np.frombuffer(column, dtype=column.typecode).copy()
        for name, column in columns.items()
    }
