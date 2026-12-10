"""Provisioning heuristics: k-shortest paths, best modulation format, first fit.

For every candidate path, in order, the formats are tried from the most to the
least spectrally efficient. Each format takes the first free block of the path
(first fit), and the GSNR is evaluated at that slot only: the lightpath is
accepted if it meets the format threshold plus the scenario margin, otherwise
the next (less efficient) format is tried. When a format finds no free block,
the less efficient ones (which need more slots) are skipped and the next path
is tried. A request is blocked by the QoT when some path had a free block, and
by the resources otherwise.

The QoT is checked for a channel ``qot_extra_slots`` slots wider than the
lightpath (same first slot): with 2, the default, the check covers the
lightpath and two guard slots; with 0, the lightpath alone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from optical_networking_gym import Modulation, PathRecord
from optical_networking_gym.envs import OpticalEnv
from optical_networking_gym.runtime.action_codec import encode_action

BlockedReason = Literal["resources", "qot"]


@dataclass(frozen=True, slots=True)
class RMSADecision:
    """Outcome of a heuristic for the current request."""

    action: int
    blocked_reason: BlockedReason | None = None
    path_index: int = -1
    path: PathRecord | None = None
    modulation_index: int = -1
    modulation: Modulation | None = None
    slot_start: int = -1
    num_slots: int = 0
    qot_num_slots: int = 0  # width of the channel whose GSNR was checked
    gsnr_db: float = float("nan")
    snr_ase_db: float = float("nan")  # of the QoT check, ASE only
    snr_nli_db: float = float("nan")  # of the QoT check, NLI only

    @property
    def accepted(self) -> bool:
        return self.blocked_reason is None


RMSAPolicy = Callable[[OpticalEnv], RMSADecision]


def _first_fit_best_modulation(
    env: OpticalEnv, path_order: Iterable[int], *, qot_extra_slots: int = 2
) -> RMSADecision:
    """First fit with the best feasible format over the paths in ``path_order``."""
    simulator = env.simulator
    context = simulator.heuristic_context()
    analysis = context.analysis
    config = context.config
    request = context.request
    qot_engine = simulator.qot_engine
    launch_power = qot_engine.launch_power_for(request)
    offsets = sorted(
        range(len(analysis.modulation_indices)),
        key=lambda offset: (
            -config.modulations[analysis.modulation_indices[offset]].spectral_efficiency
        ),
    )
    any_resources = False
    for path_index in path_order:
        path = analysis.paths[path_index]
        # First-fit slot of every format, from the most efficient, until one has
        # no free block (less efficient formats need at least as many slots).
        candidates: list[tuple[int, int, int]] = []  # (offset, slot_start, num_slots)
        for offset in offsets:
            starts = np.flatnonzero(analysis.resource_valid_starts[path_index, offset])
            if starts.size == 0:
                break
            num_slots = int(analysis.required_slots_by_path_mod[path_index, offset])
            candidates.append((offset, int(starts[0]), num_slots))
        if not candidates:
            continue
        any_resources = True
        # One preparation of the route for all the formats (bit-identical to
        # evaluating them one by one).
        summaries = qot_engine.summarize_candidates_at(
            state=context.state,
            service_id=request.service_id,
            path=path,
            candidates=[
                (
                    config.modulations[analysis.modulation_indices[offset]],
                    slot_start,
                    num_slots + qot_extra_slots,
                )
                for offset, slot_start, num_slots in candidates
            ],
            launch_power=launch_power,
        )
        for (offset, slot_start, num_slots), qot in zip(candidates, summaries, strict=True):
            if not qot.meets_threshold:
                continue
            modulation_index = int(analysis.modulation_indices[offset])
            return RMSADecision(
                action=encode_action(
                    config,
                    path_index=path_index,
                    modulation_offset=offset,
                    initial_slot=slot_start,
                ),
                path_index=path_index,
                path=path,
                modulation_index=modulation_index,
                modulation=config.modulations[modulation_index],
                slot_start=slot_start,
                num_slots=num_slots,
                qot_num_slots=num_slots + qot_extra_slots,
                gsnr_db=float(qot.osnr),
                snr_ase_db=float(qot.ase),
                snr_nli_db=float(qot.nli),
            )
    return RMSADecision(
        action=context.reject_action, blocked_reason="qot" if any_resources else "resources"
    )


def _path_count(env: OpticalEnv) -> int:
    return len(env.simulator.heuristic_context().analysis.paths)


def make_shortest_path_policy(qot_extra_slots: int = 2) -> RMSAPolicy:
    """Paths in k-shortest order."""

    def policy(env: OpticalEnv) -> RMSADecision:
        return _first_fit_best_modulation(
            env, range(_path_count(env)), qot_extra_slots=qot_extra_slots
        )

    return policy


def random_available_path(rng: np.random.Generator, qot_extra_slots: int = 2) -> RMSAPolicy:
    """Paths in a random order drawn from ``rng`` for every request."""

    def policy(env: OpticalEnv) -> RMSADecision:
        order = (int(index) for index in rng.permutation(_path_count(env)))
        return _first_fit_best_modulation(env, order, qot_extra_slots=qot_extra_slots)

    return policy
