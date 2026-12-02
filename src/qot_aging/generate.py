"""``generate``: the QoT dataset of an aging network.

Phases of a run, on one continuous request stream:

1. ``bol_saturation`` (``bol_saturation_episodes``): load the network (random-path);
2. ``bol_capture`` (``bol_capture_episodes``): shortest-path at BoL (cycle 0);
3. for every aging cycle c = 1..N:
   ``aging_saturation_c`` (``aging_saturation_episodes``): age every
   ``aging_interval`` arrivals (and, if ``maintenance_interval`` > 0, replace
   worn amplifiers every ``maintenance_interval`` arrivals), then
   ``aging_capture_c`` (``aging_capture_episodes``): static aged network.

Every arrival is recorded: accepted lightpaths as samples, blocked requests in
the blocked table. Inside each capture phase, the first
``capture_burn_in_episodes`` episodes stay ``captured=0``; later samples are
flagged ``captured=1`` (static network, steady state).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from optical_networking_gym import ScenarioConfig

from . import __version__
from .bootstrap import prepare_run
from .config import DatasetConfig
from .dataset import RunRecord, build_dataset, span_parameters, write_dataset
from .features import SampleRecorder
from .network import node_degrees, topology_file
from .provenance import scenario_config_json, software_attrs, utc_now
from .runner import PhaseStats

log = logging.getLogger(__name__)

RANDOM_POLICY = "random_path_first_fit_best_modulation"
SHORTEST_POLICY = "shortest_path_first_fit_best_modulation"

QOT_MODEL = (
    "optical-networking-gym QoTEngine, preset jocn_benchmark: closed-form GN model with the "
    "EGN modulation-format correction of the cross-channel interference (egn_xci); NLI includes "
    "the self-channel interference and the cross-channel interference of every lightpath "
    "established on the route, each with the PSD of the channel under test; ASE of one EDFA per "
    "span compensating its loss; undirected (a route and its reverse have the same GSNR)."
)
HEURISTICS = (
    "Paths in k-shortest order (random order during bol_saturation); for each path, formats from "
    "the most to the least spectrally efficient, each at its first free block (first fit); the "
    "GSNR is evaluated at that slot only, for a channel qot_extra_slots wider than the lightpath "
    "(default 2: the lightpath and two guard slots), and the lightpath is accepted if its GSNR is at least the "
    "modulation format threshold plus qot_margin_db; a format without a free block moves on to the next "
    "path. Blocked by QoT if some path had a free block, else by resources."
)
AGING = (
    "At every arrival whose request index is a multiple of aging_interval during an aging "
    "saturation phase: (i) a uniformly drawn link, then span, gets its total fibre loss raised by "
    "U(aging_attenuation_increase_db) dB; (ii) another independently drawn span gets its "
    "amplifier noise figure raised by U(aging_noise_figure_increase_db) dB, up to "
    "aging_max_noise_figure_db (amplifiers at the maximum are skipped). Aging accumulates over "
    "the cycles; capture phases do not age the network."
)
MAINTENANCE = (
    " Amplifier maintenance: at every arrival whose request index is a multiple of "
    "maintenance_interval during an aging saturation phase (after that arrival's aging event), "
    "every amplifier with a noise figure of at least maintenance_noise_figure_threshold_db is "
    "replaced by one at maintenance_replacement_noise_figure_db; fibre loss is not repaired."
)
RAGGED = (
    "copropagating_* is a CF contiguous ragged array: the rows of sample i are "
    "offsets[i]:offsets[i+1] with offsets = concatenate([0], cumsum(copropagating_count)); "
    "copropagating_sample repeats i. For every link of the route (from the source) there is one "
    "row per established lightpath on that link, so a lightpath sharing several links appears "
    "several times."
)


def run_generate(cfg: DatasetConfig, *, force: bool = False) -> Path:
    path = Path(cfg.output_dir) / f"{cfg.file_stem}.nc"
    partial_path = path.with_name(f"{path.stem}.partial.nc")
    if path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {path} (pass --force)")
    if force:
        partial_path.unlink(missing_ok=True)
    prepared = prepare_run(cfg)
    env = prepared.env
    simulator = env.simulator
    scenario: ScenarioConfig = simulator.config
    base_topology = simulator.base_topology
    degrees = node_degrees(base_topology)
    aging = prepared.aging
    random_policy = prepared.random_policy
    shortest_policy = prepared.shortest_policy
    runner = prepared.runner
    recorder = SampleRecorder(degrees)
    phases: list[PhaseStats] = []
    span_state: dict[int, tuple[Any, Any]] = {}
    created = utc_now()
    log.info("Run %s: %d arrivals, writing %s", cfg.file_stem, prepared.total_arrivals, path)

    def save(status: str) -> None:
        target = partial_path if status == "partial" else path
        attrs = _global_attrs(cfg, scenario, created, status, prepared.total_arrivals)
        record = RunRecord(
            scenario=scenario,
            topology=base_topology,
            topology_path=topology_file(scenario),
            degrees=degrees,
            samples=recorder.sample_arrays(),
            copropagating=recorder.copropagating_arrays(),
            span_state=span_state,
            aging_events=runner.aging_events,
            phases=phases,
            blocked=recorder.blocked_arrays(),
            attrs=attrs,
        )
        write_dataset(build_dataset(record), target)
        log.info("Dataset saved to %s (%s, %d samples)", target, status, len(recorder))
        if status == "complete":
            partial_path.unlink(missing_ok=True)

    phases.append(
        runner.run_phase(
            name="bol_saturation",
            kind="bol_saturation",
            cycle=0,
            episodes=cfg.bol_saturation_episodes,
            policy=random_policy,
            policy_name=RANDOM_POLICY,
            recorder=recorder,
            phase_index=len(phases),
        )
    )
    span_state[0] = span_parameters(simulator.topology)
    phases.append(
        runner.run_phase(
            name="bol_capture",
            kind="bol_capture",
            cycle=0,
            episodes=cfg.bol_capture_episodes,
            policy=shortest_policy,
            policy_name=SHORTEST_POLICY,
            recorder=recorder,
            phase_index=len(phases),
            mark_captured=True,
            burn_in_episodes=cfg.capture_burn_in_episodes,
        )
    )
    _log_blocking(phases[-1])
    if cfg.save_intermediate_datasets and cfg.aging_cycles:
        save("partial")
    for cycle in range(1, cfg.aging_cycles + 1):
        log.info("Aging cycle %d started", cycle)
        phases.append(
            runner.run_phase(
                name=f"aging_saturation_{cycle}",
                kind="aging_saturation",
                cycle=cycle,
                episodes=cfg.aging_saturation_episodes,
                policy=shortest_policy,
                policy_name=SHORTEST_POLICY,
                aging=aging,
                aging_interval=cfg.aging_interval,
                maintenance=prepared.maintenance,
                maintenance_interval=cfg.maintenance_interval,
                recorder=recorder,
                phase_index=len(phases),
            )
        )
        span_state[cycle] = span_parameters(simulator.topology)
        phases.append(
            runner.run_phase(
                name=f"aging_capture_{cycle}",
                kind="aging_capture",
                cycle=cycle,
                episodes=cfg.aging_capture_episodes,
                policy=shortest_policy,
                policy_name=SHORTEST_POLICY,
                recorder=recorder,
                phase_index=len(phases),
                mark_captured=True,
                burn_in_episodes=cfg.capture_burn_in_episodes,
            )
        )
        _log_blocking(phases[-1])
        if cfg.save_intermediate_datasets and cycle < cfg.aging_cycles:
            save("partial")
    gsnr_min = min((p.gsnr_min_db for p in phases if p.accepted), default=math.nan)
    gsnr_max = max((p.gsnr_max_db for p in phases if p.accepted), default=math.nan)
    log.info("Min. GSNR: %.3f dB, max. GSNR: %.3f dB", gsnr_min, gsnr_max)
    save("complete")
    return path


def _log_blocking(stats: PhaseStats) -> None:
    log.info(
        "Cycle %d (%s): blocked by resources %d, by QoT %d, out of %d arrivals",
        stats.cycle,
        stats.name,
        stats.blocked_resources,
        stats.blocked_qot,
        stats.arrivals,
    )


def _global_attrs(
    cfg: DatasetConfig, scenario: Any, created: str, status: str, total_arrivals: int
) -> dict[str, Any]:
    topology_path = topology_file(scenario)
    attrs: dict[str, Any] = {
        "Conventions": "CF-1.11, ACDD-1.3",
        "title": f"QoT dataset of an aging optical network ({cfg.topology_name}, {cfg.load:g} Erlang)",
        "summary": (
            "Every lightpath established by a dynamic RMSA heuristic in an optical network, "
            "from the beginning of life (cycle 0) through successive aging phases (cycles >= 1) "
            "that raise the fibre loss and amplifier noise figure of random spans, in time "
            "order. Every sample holds the request, route, spectrum and link-occupancy features "
            "at establishment, the co-propagating channels on the route, and the GSNR (target). "
            "Blocked requests, the network, its aging state per cycle, every aging event and the "
            "statistics of every phase are included; captured flags the steady-state samples "
            "of the capture phases."
        ),
        "keywords": "optical networks, quality of transmission, GSNR, network aging, domain shift, machine learning",
        "id": cfg.file_stem,
        "product_version": __version__,
        "date_created": created,
        "history": f"{created} created by qot-aging {__version__} (generate)",
        "source": "simulation with optical-networking-gym",
        "run_status": status,
        "total_arrivals": total_arrivals,
        "qot_extra_slots": cfg.qot_extra_slots,
        "frequency_start_hz": float(scenario.frequency_start),
        "frequency_slot_bandwidth_hz": float(scenario.frequency_slot_bandwidth),
        "num_spectrum_resources": int(scenario.num_spectrum_resources),
        "qot_model": QOT_MODEL,
        "heuristics": HEURISTICS,
        "aging_model": AGING + (MAINTENANCE if cfg.maintenance_interval else ""),
        "ragged_arrays": RAGGED,
        "rng": (
            "Traffic: the gym's random.Random(seed). Aging and the path order of the random "
            "heuristic: numpy Generators from numpy.random.SeedSequence(seed).spawn(2)."
        ),
        "config_json": cfg.model_dump_json(),
        "scenario_config_json": scenario_config_json(scenario),
        "topology_file_name": topology_path.name,
        "topology_file_content": topology_path.read_text(encoding="utf-8", errors="replace"),
        **software_attrs(),
    }
    for key in ("creator_name", "institution", "license", "references"):
        if value := getattr(cfg, key):
            attrs[key] = value
    return attrs
