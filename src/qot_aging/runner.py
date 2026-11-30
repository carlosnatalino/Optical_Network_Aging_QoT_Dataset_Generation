"""One continuous request stream, split into episodes and phases.

The simulator runs a single episode covering the whole run; an episode of the
study is a block of ``episode_length`` consecutive arrivals. The traffic and the
network state continue from one episode and phase to the next.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from optical_networking_gym.envs import OpticalEnv

from .aging import AgingEvent, AgingModel, AmplifierMaintenance
from .features import SampleRecorder
from .policies import RMSAPolicy

log = logging.getLogger(__name__)


@dataclass(slots=True)
class PhaseStats:
    """Outcome of one phase of the run."""

    name: str
    kind: str
    cycle: int
    policy: str
    aging: bool
    recorded: bool
    first_request: int
    episodes: int
    arrivals: int = 0
    accepted: int = 0
    blocked_resources: int = 0
    blocked_qot: int = 0
    aging_events: int = 0
    amplifier_replacements: int = 0
    samples: int = 0
    gsnr_min_db: float = math.nan
    gsnr_max_db: float = math.nan
    # Mean over the arrivals of the blocking rate of the episode so far
    # (``av_blocking_rate`` of the calibration table).
    mean_episode_blocking_rate: float = math.nan

    @property
    def blocked(self) -> int:
        return self.blocked_resources + self.blocked_qot

    @property
    def blocking_ratio(self) -> float:
        return self.blocked / self.arrivals if self.arrivals else math.nan


@dataclass(slots=True)
class StreamRunner:
    env: OpticalEnv
    episode_length: int
    total_arrivals: int
    next_request: int = 0
    aging_events: list[AgingEvent] = field(default_factory=list)

    def run_phase(
        self,
        *,
        name: str,
        kind: str,
        cycle: int,
        episodes: int,
        policy: RMSAPolicy,
        policy_name: str,
        aging: AgingModel | None = None,
        aging_interval: int = 0,
        maintenance: AmplifierMaintenance | None = None,
        maintenance_interval: int = 0,
        recorder: SampleRecorder | None = None,
        phase_index: int = 0,
        mark_captured: bool = False,
        burn_in_episodes: int = 0,
    ) -> PhaseStats:
        """Serve ``episodes`` episodes. With a ``recorder``, every accepted
        lightpath and every blocked request of the phase is recorded; in a
        ``mark_captured`` phase, the samples after ``burn_in_episodes`` episodes are
        flagged ``captured``. ``maintenance`` runs only together with ``aging``,
        after the aging event of the same request."""
        simulator = self.env.simulator
        stats = PhaseStats(
            name=name,
            kind=kind,
            cycle=cycle,
            policy=policy_name,
            aging=aging is not None,
            recorded=mark_captured,
            first_request=self.next_request,
            episodes=episodes,
        )
        rate_sum = 0.0
        for episode in range(episodes):
            episode_index = self.next_request // self.episode_length
            captured = mark_captured and episode >= burn_in_episodes
            processed = blocked = 0
            for _ in range(self.episode_length):
                if self.next_request >= self.total_arrivals:
                    raise RuntimeError(
                        "the run asks for more arrivals than the environment was built for"
                    )
                request = simulator.current_request
                if request is None or request.request_index != self.next_request:
                    raise RuntimeError(
                        f"expected request {self.next_request}, got "
                        f"{None if request is None else request.request_index}"
                    )
                if aging is not None and request.request_index % aging_interval == 0:
                    self.aging_events.extend(
                        aging.age(self.env, request_index=request.request_index, cycle=cycle)
                    )
                    stats.aging_events += 1
                if (
                    aging is not None
                    and maintenance is not None
                    and request.request_index % maintenance_interval == 0
                ):
                    replaced = maintenance.maintain(
                        self.env, request_index=request.request_index, cycle=cycle
                    )
                    self.aging_events.extend(replaced)
                    stats.amplifier_replacements += len(replaced)
                decision = policy(self.env)
                if recorder is not None:
                    recorder.record(
                        self.env,
                        decision,
                        cycle=cycle,
                        episode=episode_index,
                        phase=phase_index,
                        captured=captured,
                    )
                if decision.accepted:
                    stats.gsnr_min_db = float(np.fmin(stats.gsnr_min_db, decision.gsnr_db))
                    stats.gsnr_max_db = float(np.fmax(stats.gsnr_max_db, decision.gsnr_db))
                    stats.accepted += 1
                    if recorder is not None:
                        stats.samples += 1
                elif decision.blocked_reason == "resources":
                    stats.blocked_resources += 1
                    blocked += 1
                else:
                    stats.blocked_qot += 1
                    blocked += 1
                _, _, terminated, truncated, _ = self.env.step(decision.action)
                transition = simulator.last_transition
                if transition is None or bool(transition.accepted) != decision.accepted:
                    raise RuntimeError(
                        f"request {request.request_index}: the environment did not apply the decision"
                    )
                if recorder is not None and decision.accepted:
                    recorder.set_lightpath_gsnr(float(transition.osnr))
                self.next_request += 1
                if (terminated or truncated) != (self.next_request == self.total_arrivals):
                    raise RuntimeError("the environment episode ended before the end of the run")
                processed += 1
                stats.arrivals += 1
                rate_sum += blocked / processed
            if episode % 10 == 0 or episode == episodes - 1:
                log.info(
                    "%s episode %d/%d: blocking %.4f (%d/%d), samples %d",
                    name,
                    episode + 1,
                    episodes,
                    blocked / processed,
                    blocked,
                    processed,
                    stats.samples,
                )
        if stats.arrivals:
            stats.mean_episode_blocking_rate = rate_sum / stats.arrivals
        log.info(
            "%s finished: %d arrivals, blocked %d (resources %d, QoT %d), %d aging events, "
            "%d amplifier replacements, %d samples",
            name,
            stats.arrivals,
            stats.blocked,
            stats.blocked_resources,
            stats.blocked_qot,
            stats.aging_events,
            stats.amplifier_replacements,
            stats.samples,
        )
        return stats
