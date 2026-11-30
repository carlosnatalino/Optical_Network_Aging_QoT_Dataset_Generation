"""Network aging, applied through the gym's runtime span updates
(``OpticalEnv.update_spans``).

An aging event (i) raises the total fibre loss of a uniformly drawn span (a
uniform link, then a uniform span of it) by a uniform amount of dB, and (ii)
raises the noise figure of the amplifier of another, independently drawn span
by a uniform amount of dB, up to a maximum; an amplifier already at the
maximum is left unchanged.

Optional amplifier maintenance replaces every amplifier whose noise figure
reached a threshold by a new one; fibre loss is never repaired.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from optical_networking_gym import SpanUpdate
from optical_networking_gym.envs import OpticalEnv

KIND_ATTENUATION = 0
KIND_NOISE_FIGURE = 1
KIND_AMPLIFIER_REPLACEMENT = 2


@dataclass(frozen=True, slots=True)
class AgingEvent:
    """One change of the physical layer (or a skipped one, ``applied=False``)."""

    request_index: int
    cycle: int
    kind: (
        int  # KIND_ATTENUATION (dB/km values), KIND_NOISE_FIGURE or KIND_AMPLIFIER_REPLACEMENT (dB)
    )
    link_id: int
    span_index: int
    value_before: float
    value_after: float
    applied: bool


class AgingModel:
    def __init__(
        self,
        *,
        attenuation_increase_db: tuple[float, float],
        noise_figure_increase_db: tuple[float, float],
        max_noise_figure_db: float,
        rng: np.random.Generator,
    ) -> None:
        self.attenuation_increase_db = attenuation_increase_db
        self.noise_figure_increase_db = noise_figure_increase_db
        self.max_noise_figure_db = max_noise_figure_db
        self.rng = rng

    def _draw_span(self, env: OpticalEnv) -> tuple[int, int]:
        links = env.simulator.topology.links
        link_id = int(self.rng.integers(len(links)))
        return link_id, int(self.rng.integers(len(links[link_id].spans)))

    def _uniform(self, bounds: tuple[float, float]) -> float:
        low, high = bounds
        return float(low + self.rng.random() * (high - low))

    def age(self, env: OpticalEnv, *, request_index: int, cycle: int) -> list[AgingEvent]:
        """Apply one aging event to the environment and return what changed."""
        links = env.simulator.topology.links
        events: list[AgingEvent] = []
        updates: list[SpanUpdate] = []

        def event(
            kind: int, link_id: int, span_index: int, before: float, after: float, applied: bool
        ) -> None:
            events.append(
                AgingEvent(request_index, cycle, kind, link_id, span_index, before, after, applied)
            )

        link_id, span_index = self._draw_span(env)
        span = links[link_id].spans[span_index]
        total_loss_db = span.attenuation_db_per_km * span.length_km
        attenuation = (total_loss_db + self._uniform(self.attenuation_increase_db)) / span.length_km
        updates.append(SpanUpdate(link_id, span_index, attenuation_db_per_km=attenuation))
        event(KIND_ATTENUATION, link_id, span_index, span.attenuation_db_per_km, attenuation, True)

        # Each update sets one field, so both apply if the two draws hit the same span.
        link_id, span_index = self._draw_span(env)
        noise_figure = links[link_id].spans[span_index].noise_figure_db
        if noise_figure >= self.max_noise_figure_db:
            event(KIND_NOISE_FIGURE, link_id, span_index, noise_figure, noise_figure, False)
        else:
            increase = self._uniform(self.noise_figure_increase_db)
            new_noise_figure = min(noise_figure + increase, self.max_noise_figure_db)
            updates.append(SpanUpdate(link_id, span_index, noise_figure_db=new_noise_figure))
            event(KIND_NOISE_FIGURE, link_id, span_index, noise_figure, new_noise_figure, True)

        env.update_spans(updates)
        return events


class AmplifierMaintenance:
    """Replace every amplifier at or above ``threshold_db`` by one at ``replacement_db``."""

    def __init__(self, *, threshold_db: float, replacement_db: float) -> None:
        self.threshold_db = threshold_db
        self.replacement_db = replacement_db

    def maintain(self, env: OpticalEnv, *, request_index: int, cycle: int) -> list[AgingEvent]:
        """Replace the worn amplifiers and return one event per replacement."""
        events: list[AgingEvent] = []
        updates: list[SpanUpdate] = []
        for link_id, link in enumerate(env.simulator.topology.links):
            for span_index, span in enumerate(link.spans):
                if span.noise_figure_db >= self.threshold_db:
                    updates.append(
                        SpanUpdate(link_id, span_index, noise_figure_db=self.replacement_db)
                    )
                    events.append(
                        AgingEvent(
                            request_index,
                            cycle,
                            KIND_AMPLIFIER_REPLACEMENT,
                            link_id,
                            span_index,
                            span.noise_figure_db,
                            self.replacement_db,
                            True,
                        )
                    )
        if updates:
            env.update_spans(updates)
        return events
