"""The dataset of a run as a self-documented ``xarray.Dataset`` / netCDF-4 file.

One file holds the lightpaths recorded at the beginning of life (BoL, cycle 0)
and after every aging cycle (cycles 1..N), with the network they were recorded
on: links, spans and their aging state per cycle, k-shortest paths, formats,
the log of every aging event and the statistics of every phase.

Format choices (interoperability first, then size):

* netCDF-4 (HDF5) through h5netcdf, CF-1.11 and ACDD-1.3 metadata: one file,
  readable by xarray, netCDF-C/Java tools, MATLAB, R and Julia;
* deflate (zlib) level 5 with the byte shuffle filter, the only compression
  every netCDF-4/HDF5 reader supports without plugins;
* the smallest exact integer types, int8 instead of booleans (with
  ``flag_values``/``flag_meanings``), and centre frequencies packed as int16
  with CF ``scale_factor``/``add_offset`` (exact on the slot grid:
    ``scale_factor`` = ``frequency_slot_bandwidth_hz`` / 2),
  which netCDF readers unpack to Hz;
* the variable-length list of co-propagating channels of every sample as a CF
  contiguous ragged array (``copropagating_count`` with ``sample_dimension``).
"""

from __future__ import annotations

import os
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from optical_networking_gym import ScenarioConfig, TopologyModel
from xarray import SerializationWarning

from .aging import KIND_AMPLIFIER_REPLACEMENT, KIND_ATTENUATION, KIND_NOISE_FIGURE, AgingEvent
from .features import BLOCKED_BY_QOT, BLOCKED_BY_RESOURCES
from .runner import PhaseStats

COMPRESSION_LEVEL = 5
SAMPLE_CHUNK = 1 << 16
ROW_CHUNK = 1 << 18
FREQUENCY_PACKED_VARIABLES = ("center_frequency_hz", "copropagating_center_frequency_hz")


@dataclass(frozen=True, slots=True)
class VarSpec:
    dims: tuple[str, ...]
    long_name: str
    units: str | None
    description: str
    extra: Mapping[str, Any] = field(default_factory=dict)


S = ("sample",)
R = ("copropagating",)

SCHEMA: dict[str, VarSpec] = {
    # --- Recorded lightpaths --------------------------------------------------
    "sample_cycle": VarSpec(S, "aging cycle of the sample", "1", "Aging cycle label of the sample's phase (index into `cycle`): 0 in beginning of life phases; c >= 1 in `aging_saturation_c` and `aging_capture_c`; during aging saturation the live network changes between arrivals (see `aging_event`); the cycle tables store only the snapshot at the end of that saturation."),
    "sample_phase": VarSpec(S, "phase of the sample", "1", "Phase of the run in which the lightpath was established (index into `phase`)."),
    "captured": VarSpec(S, "captured sample", "1", "1 for the samples of the capture phases after their first capture_burn_in_episodes episodes: shortest-path provisioning on a static network in steady state.", extra={"flag_values": np.array([0, 1], np.int8), "flag_meanings": "other captured"}),
    "arrival_time": VarSpec(S, "arrival time", "1", "Simulation time of the request arrival (see scenario `mean_holding_time`; mean inter-arrival time = holding time / load)."),
    "active_lightpaths": VarSpec(S, "established lightpaths", "1", "Number of lightpaths established in the network when the request arrived."),
    "request_index": VarSpec(S, "request index", "1", "Arrival index of the request in the continuous request stream of the run."),
    "sample_episode": VarSpec(S, "episode of the sample", "1", "Episode of the request (request_index // episode_length), counted from the start of the run."),
    "source": VarSpec(S, "source node", "1", "Source node of the request (index into `node`)."),
    "destination": VarSpec(S, "destination node", "1", "Destination node of the request (index into `node`)."),
    "bit_rate_gbps": VarSpec(S, "bit rate", "Gbit/s", "Requested bit rate."),
    "path_id": VarSpec(S, "route", "1", "Iindex into `path` (path/link sequence in `path_nodes`/`path_links`); One record per node pair and rank serves both directions; travel direction is `route_reversed`."),
    "route_rank": VarSpec(S, "route rank", "1", "Rank of the route among the k shortest paths of the node pair (0 = shortest)."),
    "route_reversed": VarSpec(S, "route traversed backwards", "1", "1 if the source of the request is the last node of `path_nodes` of `path_id`.", extra={"flag_values": np.array([0, 1], np.int8), "flag_meanings": "forward backward"}),
    "route_length_km": VarSpec(S, "route length", "km", "Length of the route."),
    "route_link_length_mean_km": VarSpec(S, "mean link length of the route", "km", "Mean length of the links of the route."),
    "route_link_length_min_km": VarSpec(S, "shortest link of the route", "km", "Length of the shortest link of the route."),
    "route_link_length_max_km": VarSpec(S, "longest link of the route", "km", "Length of the longest link of the route."),
    "route_hops": VarSpec(S, "route hops", "1", "Number of links of the route."),
    "route_spans": VarSpec(S, "route spans", "1", "Number of amplified fibre spans of the route."),
    "route_links": VarSpec((*S, "link"), "links of the route", "1", "1 for the links traversed by the route, 0 otherwise.", {"flag_values": np.array([0, 1], np.int8), "flag_meanings": "not_traversed traversed"}),
    "center_frequency_hz": VarSpec(S, "centre frequency of the QoT-checked channel", "Hz", "Centre frequency of the channel whose GSNR is gsnr_db: frequency_start_hz + frequency_slot_bandwidth_hz * (slot_start + (num_slots + qot_extra_slots) / 2), qot_extra_slots being a global attribute (2: the lightpath and two guard slots; 0: the lightpath alone)."),
    "spectral_efficiency": VarSpec(S, "spectral efficiency of the format", "bit/s/Hz", "Spectral efficiency of the modulation format."),
    "modulation_index": VarSpec(S, "modulation format", "1", "Modulation format (index into `modulation`)."),
    "slot_start": VarSpec(S, "first frequency slot", "1", "First frequency slot of the lightpath (first fit)."),
    "num_slots": VarSpec(S, "number of frequency slots", "1", "Frequency slots of the lightpath, without the guard band."),
    "source_degree": VarSpec(S, "source degree", "1", "Number of links of the source node."),
    "destination_degree": VarSpec(S, "destination degree", "1", "Number of links of the destination node."),
    "route_free_slot_ratio_min": VarSpec(S, "minimum free-slot ratio of the route links", "1", "Minimum over the links of the route of the fraction of FREE frequency slots, before the lightpath is provisioned. Slots used by lightpaths count as occupied; guard slots count as free."),
    "route_free_slot_ratio_max": VarSpec(S, "maximum free-slot ratio of the route links", "1", "Maximum over the links of the route of the fraction of free frequency slots, before the lightpath is provisioned. Slots used by lightpaths count as occupied; guard slots count as free."),
    "route_free_slot_ratio_mean": VarSpec(S, "mean free-slot ratio of the route links", "1", "Mean over the links of the route of the fraction of free frequency slots, before the lightpath is provisioned. Slots used by lightpaths count as occupied; guard slots count as free."),
    "route_free_slot_ratio_std": VarSpec(S, "standard deviation of the free-slot ratio of the route links", "1", "Population standard deviation over the links of the route of the fraction of free frequency slots, before the lightpath is provisioned. Slots used by lightpaths count as occupied; guard slots count as free."),
    "copropagating_count": VarSpec(S, "number of co-propagating channel records", "1", "Rows of the `copropagating` table that belong to the sample (one per established lightpath and per route link it shares).", extra={"sample_dimension": "copropagating"}),
    "gsnr_db": VarSpec(S, "generalised SNR of the QoT check", "dB", "GSNR checked by the heuristic before establishment (ASE and NLI, including the cross-channel interference of the established lightpaths) for a channel starting at slot_start and num_slots + qot_extra_slots slots wide (the regression target)."),
    "gsnr_margin_db": VarSpec(S, "GSNR margin", "dB", "gsnr_db minus the modulation format GSNR threshold (the provisioning margin `qot_margin_db` is not subtracted)."),
    "snr_ase_db": VarSpec(S, "SNR of the QoT check, ASE only", "dB", "SNR of the QoT-checked channel (see gsnr_db) considering only the amplified spontaneous emission noise."),
    "snr_nli_db": VarSpec(S, "SNR of the QoT check, NLI only", "dB", "SNR of the QoT-checked channel (see gsnr_db) considering only the nonlinear interference (self- and cross-channel)."),
    "lightpath_gsnr_db": VarSpec(S, "generalised SNR of the lightpath", "dB", "GSNR of the established lightpath itself (num_slots wide, centred at frequency_start_hz + frequency_slot_bandwidth_hz * (slot_start + num_slots / 2)), as computed by the environment at establishment; equals gsnr_db when qot_extra_slots is 0."),
    # --- Co-propagating channels (contiguous ragged array) --------------------
    "copropagating_sample": VarSpec(R, "sample index", "1", "Index along `sample` of the lightpath this row belongs to. Rows are contiguous by sample (see `copropagating_count`)."),
    "copropagating_link": VarSpec(R, "link of the channel record", "1", "Link of the route on which the channel was found (index into `link`); rows follow the route from the source."),
    "copropagating_center_frequency_hz": VarSpec(R, "centre frequency of the co-propagating channel", "Hz", "Centre frequency of an established lightpath that shares the link with the sample."),
    "copropagating_num_slots": VarSpec(R, "frequency slots of the co-propagating channel", "1", "Frequency slots (without the guard band) of an established lightpath that shares the link with the sample."),
    # --- Network ---------------------------------------------------------------
    "node_degree": VarSpec(("node",), "node degree", "1", "Number of links of the node."),
    "node_x": VarSpec(("node",), "node x coordinate", None, "Node x coordinate from the topology file (longitude when geographical)."),
    "node_y": VarSpec(("node",), "node y coordinate", None, "Node y coordinate from the topology file (latitude when geographical)."),
    "link_source": VarSpec(("link",), "link source node", "1", "First node of the link (index into `node`)."),
    "link_target": VarSpec(("link",), "link target node", "1", "Second node of the link (index into `node`)."),
    "link_length_km": VarSpec(("link",), "link length", "km", "Length of the link."),
    "link_num_spans": VarSpec(("link",), "spans of the link", "1", "Number of amplified fibre spans of the link."),
    "span_link": VarSpec(("span",), "link of the span", "1", "Link of the span (index into `link`)."),
    "span_index_in_link": VarSpec(("span",), "position of the span in its link", "1", "Position of the span in its link (0 is the first span after the link's source)."),
    "span_length_km": VarSpec(("span",), "span length", "km", "Fibre length of the span."),
    "span_attenuation_db_per_km": VarSpec(("cycle", "span"), "fibre attenuation", "dB/km", "Fibre loss coefficient after the saturation of this cycle (BoL after `bol_saturation`; cycle c after `aging_saturation_c`). Matches the live network for capture samples with `sample_cycle == cycle`; during aging saturation use `aging_event` for the per-arrival state."),    
    "span_noise_figure_db": VarSpec(("cycle", "span"), "amplifier noise figure", "dB", "Amplifier NF after the saturation of this cycle (same snapshot rules as `span_attenuation_db_per_km`)."),
    "path_source": VarSpec(("path",), "first node of the path", "1", "First node of the path (index into `node`)."),
    "path_destination": VarSpec(("path",), "last node of the path", "1", "Last node of the path (index into `node`)."),
    "path_rank": VarSpec(("path",), "path rank", "1", "Rank among the k shortest paths of the node pair (0 = shortest)."),
    "path_hops": VarSpec(("path",), "path hops", "1", "Number of links of the path."),
    "path_length_km": VarSpec(("path",), "path length", "km", "Length of the path."),
    "path_nodes": VarSpec(("path", "path_node_position"), "nodes of the path", "1", "Nodes of the path in order (index into `node`); -1 beyond the path."),
    "path_links": VarSpec(("path", "path_hop"), "links of the path", "1", "Links of the path in order (index into `link`); -1 beyond the path."),
    "modulation_spectral_efficiency": VarSpec(("modulation",), "spectral efficiency", "bit/s/Hz", "Spectral efficiency of the modulation format."),
    "modulation_gsnr_threshold_db": VarSpec(("modulation",), "GSNR threshold", "dB", "Minimum GSNR of the modulation format (SD-FEC)."),
    # --- Aging log -------------------------------------------------------------
    "aging_event_request_index": VarSpec(("aging_event",), "request index of the aging event", "1", "The network aged (or was maintained) right before this request was served."),
    "aging_event_cycle": VarSpec(("aging_event",), "aging cycle of the event", "1", "Aging cycle (index into `cycle`) whose aging phase produced the event."),
    "aging_event_kind": VarSpec(("aging_event",), "aged parameter", "1", "Parameter changed by the event: fibre attenuation or amplifier noise figure raised by aging, or the noise figure reset by an amplifier replacement (maintenance).", extra={"flag_values": np.array([KIND_ATTENUATION, KIND_NOISE_FIGURE, KIND_AMPLIFIER_REPLACEMENT], np.int8), "flag_meanings": "fibre_attenuation amplifier_noise_figure amplifier_replacement"}),
    "aging_event_span": VarSpec(("aging_event",), "aged span", "1", "Span changed by the event (index into `span`)."),
    "aging_event_value_before": VarSpec(("aging_event",), "value before the event", None, "Value before the event: dB/km for fibre attenuation, dB for amplifier noise figure and amplifier replacement."),
    "aging_event_value_after": VarSpec(("aging_event",), "value after the event", None, "Value after the event: dB/km for fibre attenuation, dB for amplifier noise figure and amplifier replacement."),
    "aging_event_applied": VarSpec(("aging_event",), "event applied", "1", "0 only for amplifier NF aging skipped because the amplifier was already at the maximum noise figure; fibre aging and maintenance replacements are always applied.", extra={"flag_values": np.array([0, 1], np.int8), "flag_meanings": "skipped applied"}),
    # --- Phases ----------------------------------------------------------------
    "phase_kind": VarSpec(("phase",), "phase kind", None, "bol_saturation, bol_capture, aging_saturation or aging_capture."),
    "phase_cycle": VarSpec(("phase",), "aging cycle of the phase", "1", "Aging cycle of the phase (index into `cycle`)."),
    "phase_policy": VarSpec(("phase",), "provisioning heuristic", None, "random_path_first_fit_best_modulation or shortest_path_first_fit_best_modulation."),
    "phase_aging": VarSpec(("phase",), "network aging during the phase", "1", "1 if the network aged during the phase.", extra={"flag_values": np.array([0, 1], np.int8), "flag_meanings": "static aging"}),
    "phase_recorded": VarSpec(("phase",), "capture phase", "1", "1 for a capture phase, whose samples after the warm-up episodes are flagged `captured`.", extra={"flag_values": np.array([0, 1], np.int8), "flag_meanings": "saturation capture"}),
    "phase_first_request": VarSpec(("phase",), "first request of the phase", "1", "Request index of the first arrival of the phase."),
    "phase_episodes": VarSpec(("phase",), "episodes of the phase", "1", "Number of episodes of the phase."),
    "phase_arrivals": VarSpec(("phase",), "arrivals of the phase", "1", "Number of requests of the phase."),
    "phase_accepted": VarSpec(("phase",), "accepted requests", "1", "Requests accepted during the phase."),
    "phase_blocked_resources": VarSpec(("phase",), "requests blocked by resources", "1", "Requests without a free spectrum block on any candidate path."),
    "phase_blocked_qot": VarSpec(("phase",), "requests blocked by QoT", "1", "Requests with a free block on some candidate path but no format meeting its GSNR threshold plus margin."),
    "phase_aging_steps": VarSpec(("phase",), "aging steps of the phase", "1", "Number of aging steps in the phase (each call ages one fibre and one amplifier, unless the NF raise is skipped at the cap). Each step writes two `aging_event` rows; this count is not `sizes['aging_event']`"),
    "phase_amplifier_replacements": VarSpec(("phase",), "amplifier replacements of the phase", "1", "Number of amplifiers replaced by maintenance during the phase (0 when maintenance_interval is 0)."),
    "phase_samples": VarSpec(("phase",), "samples of the phase", "1", "Samples of the phase (every accepted lightpath)."),
    "phase_gsnr_min_db": VarSpec(("phase",), "minimum GSNR of the accepted lightpaths", "dB", "Minimum `gsnr_db` among accepted requests of the phase (not `lightpath_gsnr_db`)"),
    "phase_gsnr_max_db": VarSpec(("phase",), "maximum GSNR of the accepted lightpaths", "dB", "Maximum `gsnr_db` among accepted requests of the phase (not `lightpath_gsnr_db`)"),
    # --- Blocked requests --------------------------------------------------------
    "blocked_request_index": VarSpec(("blocked",), "request index", "1", "Arrival index of the blocked request; with request_index of the samples, every arrival of the run is in the file once."),
    "blocked_arrival_time": VarSpec(("blocked",), "arrival time", "1", "Simulation time of the blocked request."),
    "blocked_episode": VarSpec(("blocked",), "episode", "1", "Episode of the request (request_index // episode_length)."),
    "blocked_phase": VarSpec(("blocked",), "phase", "1", "Phase of the run (index into `phase`)."),
    "blocked_cycle": VarSpec(("blocked",), "aging cycle", "1", "Aging cycle (index into `cycle`)."),
    "blocked_source": VarSpec(("blocked",), "source node", "1", "Source node of the request (index into `node`)."),
    "blocked_destination": VarSpec(("blocked",), "destination node", "1", "Destination node of the request (index into `node`)."),
    "blocked_bit_rate_gbps": VarSpec(("blocked",), "bit rate", "Gbit/s", "Requested bit rate."),
    "blocked_reason": VarSpec(("blocked",), "blocking reason", "1", "resources: no free spectrum block on any candidate path; qot: a free block on some path, but no format meeting its GSNR threshold plus margin.", extra={"flag_values": np.array([BLOCKED_BY_RESOURCES, BLOCKED_BY_QOT], np.int8), "flag_meanings": "resources qot"}),
    "blocked_active_lightpaths": VarSpec(("blocked",), "established lightpaths", "1", "Number of lightpaths established in the network when the request arrived."),
}  # fmt: skip

COORDINATE_ATTRS: dict[str, dict[str, str]] = {
    "node": {"long_name": "node name", "description": "Node names of the topology file."},
    "link": {"long_name": "link id", "description": "Link ids of the gym topology."},
    "span": {
        "long_name": "span id",
        "description": "Spans of all links, link by link, from each link's source.",
    },
    "path": {
        "long_name": "path id",
        "description": "k-shortest path records (one direction per node pair and rank; reverse travel uses `route_reversed`).",
    },
    "modulation": {
        "long_name": "modulation format",
        "description": "Modulation formats, from the least to the most spectrally efficient.",
    },
    "cycle": {
        "long_name": "aging cycle",
        "description": "0 = beginning of life snapshot after `bol_saturation`; c >= 1 = snapshot afterthe aging phase of cycle c `aging_saturation_c`. Index for span_* tables; see sample_cycle.",
    },
    "phase": {
        "long_name": "phase of the run",
        "description": "Phases of the run in execution order.",
    },
}


@dataclass(slots=True)
class RunRecord:
    """Everything a run produces, gathered for :func:`build_dataset`."""

    scenario: ScenarioConfig
    topology: TopologyModel  # the pristine (BoL) topology
    topology_path: Path
    degrees: np.ndarray
    samples: dict[str, np.ndarray]
    copropagating: dict[str, np.ndarray]
    span_state: dict[int, tuple[np.ndarray, np.ndarray]]  # cycle -> (attenuation, noise figure)
    aging_events: Sequence[AgingEvent]
    phases: Sequence[PhaseStats]
    blocked: dict[str, np.ndarray]
    attrs: dict[str, Any]


def span_parameters(topology: TopologyModel) -> tuple[np.ndarray, np.ndarray]:
    """Attenuation (dB/km) and noise figure (dB) of every span, link by link."""
    spans = [span for link in topology.links for span in link.spans]
    return (
        np.array([span.attenuation_db_per_km for span in spans], np.float64),
        np.array([span.noise_figure_db for span in spans], np.float64),
    )


def _variable(name: str, values: Any, dtype: Any | None = None) -> xr.Variable:
    spec = SCHEMA[name]
    data = np.asarray(values, dtype=dtype)
    attrs: dict[str, Any] = {"long_name": spec.long_name}
    if spec.units is not None:
        attrs["units"] = spec.units
    attrs["description"] = spec.description
    attrs.update(spec.extra)
    return xr.Variable(spec.dims, data, attrs)


def _node_coordinates(
    topology: TopologyModel, topology_path: Path
) -> tuple[np.ndarray, np.ndarray, str]:
    x = np.full(topology.node_count, np.nan)
    y = np.full(topology.node_count, np.nan)
    coordinates_type = "unknown"
    if topology_path.suffix == ".xml":
        for element in ET.parse(topology_path).getroot().iter():
            tag = element.tag.rsplit("}", 1)[-1]
            if tag == "nodes":
                coordinates_type = element.get("coordinatesType", coordinates_type)
            node_id = element.get("id")
            if tag != "node" or node_id not in topology.node_index_by_name:
                continue
            index = topology.node_index_by_name[node_id]
            for child in element.iter():
                child_tag = child.tag.rsplit("}", 1)[-1]
                if child_tag in ("x", "y") and child.text:
                    (x if child_tag == "x" else y)[index] = float(child.text)
    return x, y, coordinates_type


def build_dataset(run: RunRecord) -> xr.Dataset:
    scenario, topology = run.scenario, run.topology
    variables: dict[str, xr.Variable] = {}

    # Recorded lightpaths.
    samples = dict(run.samples)
    frequency_start = float(scenario.frequency_start)
    half_slot = float(scenario.frequency_slot_bandwidth) / 2.0
    code = samples.pop("frequency_code")
    variables["center_frequency_hz"] = _variable(
        "center_frequency_hz", frequency_start + half_slot * code, np.float64
    )
    for name, values in samples.items():
        variables[name] = _variable(name, values)
    paths = sorted(topology.paths, key=lambda record: record.id)
    if [record.id for record in paths] != list(range(len(paths))):
        raise ValueError("path ids are expected to be 0..n-1")
    max_hops = max(record.hops for record in paths)
    path_nodes = np.full((len(paths), max_hops + 1), -1, np.int16)
    path_links = np.full((len(paths), max_hops), -1, np.int16)
    for record in paths:
        path_nodes[record.id, : len(record.node_indices)] = record.node_indices
        path_links[record.id, : len(record.link_ids)] = record.link_ids
    sample_links = path_links[samples["path_id"]]
    traversed = np.zeros((sample_links.shape[0], topology.link_count), np.int8)
    rows, positions = np.nonzero(sample_links >= 0)
    traversed[rows, sample_links[rows, positions]] = 1
    variables["route_links"] = _variable("route_links", traversed)

    coprop = dict(run.copropagating)
    coprop_code = coprop.pop("copropagating_frequency_code")
    variables["copropagating_center_frequency_hz"] = _variable(
        "copropagating_center_frequency_hz", frequency_start + half_slot * coprop_code, np.float64
    )
    for name, values in coprop.items():
        variables[name] = _variable(name, values)

    # Network.
    node_x, node_y, coordinates_type = _node_coordinates(topology, run.topology_path)
    variables["node_degree"] = _variable("node_degree", run.degrees, np.int8)
    variables["node_x"] = _variable("node_x", node_x)
    variables["node_y"] = _variable("node_y", node_y)
    if coordinates_type == "geographical":
        variables["node_x"].attrs["units"] = "degrees_east"
        variables["node_y"].attrs["units"] = "degrees_north"
    links = topology.links
    variables["link_source"] = _variable(
        "link_source", [link.source_index for link in links], np.int16
    )
    variables["link_target"] = _variable(
        "link_target", [link.target_index for link in links], np.int16
    )
    variables["link_length_km"] = _variable(
        "link_length_km", [link.length_km for link in links], np.float64
    )
    variables["link_num_spans"] = _variable(
        "link_num_spans", [len(link.spans) for link in links], np.int16
    )
    span_link = np.array([link.id for link in links for _ in link.spans], np.int16)
    span_offsets = np.concatenate(([0], np.cumsum([len(link.spans) for link in links])))
    variables["span_link"] = _variable("span_link", span_link)
    variables["span_index_in_link"] = _variable(
        "span_index_in_link", [index for link in links for index in range(len(link.spans))], np.int8
    )
    variables["span_length_km"] = _variable(
        "span_length_km", [span.length_km for link in links for span in link.spans], np.float64
    )
    cycles = sorted(run.span_state)
    variables["span_attenuation_db_per_km"] = _variable(
        "span_attenuation_db_per_km",
        np.stack([run.span_state[c][0] for c in cycles])
        if cycles
        else np.empty((0, span_link.size)),
    )
    variables["span_noise_figure_db"] = _variable(
        "span_noise_figure_db",
        np.stack([run.span_state[c][1] for c in cycles])
        if cycles
        else np.empty((0, span_link.size)),
    )
    variables["path_source"] = _variable("path_source", path_nodes[:, 0])
    variables["path_destination"] = _variable(
        "path_destination", [r.node_indices[-1] for r in paths], np.int16
    )
    variables["path_rank"] = _variable("path_rank", [r.k for r in paths], np.int8)
    variables["path_hops"] = _variable("path_hops", [r.hops for r in paths], np.int8)
    variables["path_length_km"] = _variable(
        "path_length_km", [r.length_km for r in paths], np.float64
    )
    variables["path_nodes"] = _variable("path_nodes", path_nodes)
    variables["path_links"] = _variable("path_links", path_links)
    modulations = scenario.modulations
    variables["modulation_spectral_efficiency"] = _variable(
        "modulation_spectral_efficiency", [m.spectral_efficiency for m in modulations], np.int8
    )
    variables["modulation_gsnr_threshold_db"] = _variable(
        "modulation_gsnr_threshold_db", [m.minimum_osnr for m in modulations], np.float64
    )

    # Aging log.
    events = run.aging_events
    variables["aging_event_request_index"] = _variable(
        "aging_event_request_index", [e.request_index for e in events], np.int64
    )
    variables["aging_event_cycle"] = _variable(
        "aging_event_cycle", [e.cycle for e in events], np.int16
    )
    variables["aging_event_kind"] = _variable("aging_event_kind", [e.kind for e in events], np.int8)
    variables["aging_event_span"] = _variable(
        "aging_event_span", [span_offsets[e.link_id] + e.span_index for e in events], np.int32
    )
    variables["aging_event_value_before"] = _variable(
        "aging_event_value_before", [e.value_before for e in events], np.float64
    )
    variables["aging_event_value_after"] = _variable(
        "aging_event_value_after", [e.value_after for e in events], np.float64
    )
    variables["aging_event_applied"] = _variable(
        "aging_event_applied", [e.applied for e in events], np.int8
    )

    # Phases.
    phases = run.phases
    variables["phase_kind"] = _variable("phase_kind", [p.kind for p in phases], str)
    variables["phase_cycle"] = _variable("phase_cycle", [p.cycle for p in phases], np.int16)
    variables["phase_policy"] = _variable("phase_policy", [p.policy for p in phases], str)
    variables["phase_aging"] = _variable("phase_aging", [p.aging for p in phases], np.int8)
    variables["phase_recorded"] = _variable("phase_recorded", [p.recorded for p in phases], np.int8)
    for name in (
        "first_request",
        "episodes",
        "arrivals",
        "accepted",
        "blocked_resources",
        "blocked_qot",
        "aging_steps",
        "amplifier_replacements",
        "samples",
    ):
        variables[f"phase_{name}"] = _variable(
            f"phase_{name}", [getattr(p, name) for p in phases], np.int64
        )
    variables["phase_gsnr_min_db"] = _variable(
        "phase_gsnr_min_db", [p.gsnr_min_db for p in phases], np.float64
    )
    variables["phase_gsnr_max_db"] = _variable(
        "phase_gsnr_max_db", [p.gsnr_max_db for p in phases], np.float64
    )

    # Blocked requests.
    for name, values in run.blocked.items():
        variables[name] = _variable(name, values)

    coords = {
        "node": ("node", list(topology.node_names)),
        "link": ("link", np.arange(topology.link_count, dtype=np.int16)),
        "span": ("span", np.arange(span_link.size, dtype=np.int32)),
        "path": ("path", np.arange(len(paths), dtype=np.int32)),
        "modulation": ("modulation", [m.name for m in modulations]),
        "cycle": ("cycle", np.asarray(cycles, dtype=np.int16)),
        "phase": ("phase", [p.name for p in phases]),
    }
    # Sample identifiers are coordinates, so that ``data_vars`` holds features and targets.
    dataset = xr.Dataset(variables, coords=coords).set_coords(
        [
            "sample_cycle",
            "sample_phase",
            "sample_episode",
            "request_index",
            "captured",
            "arrival_time",
        ]
    )
    for name, attrs in COORDINATE_ATTRS.items():
        dataset[name].attrs.update(attrs)
    dataset.attrs = dict(run.attrs)
    dataset.attrs["topology_coordinates_type"] = coordinates_type
    return dataset


def encoding_for(dataset: xr.Dataset) -> dict[str, dict[str, Any]]:
    """Compression, chunking and packing of every variable."""
    encoding: dict[str, dict[str, Any]] = {}
    for name, variable in dataset.variables.items():
        if variable.dtype.kind in "OUS" or variable.size == 0:
            continue
        first = variable.dims[0]
        chunk = SAMPLE_CHUNK if first == "sample" else ROW_CHUNK
        chunks = tuple(
            min(size, chunk) if index == 0 else size for index, size in enumerate(variable.shape)
        )
        entry: dict[str, Any] = {
            "zlib": True,
            "complevel": COMPRESSION_LEVEL,
            "shuffle": True,
            "chunksizes": chunks,
        }
        if name in FREQUENCY_PACKED_VARIABLES:
            entry |= {
                "dtype": "int16",
                "scale_factor": np.float64(dataset.attrs["frequency_slot_bandwidth_hz"] / 2.0),
                "add_offset": np.float64(dataset.attrs["frequency_start_hz"]),
                "_FillValue": None,
            }
        encoding[str(name)] = entry
    return encoding


def write_dataset(dataset: xr.Dataset, path: Path) -> Path:
    """Write atomically (temporary file, then rename) as netCDF-4 with h5netcdf."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with warnings.catch_warnings():
        # Packed frequencies have no _FillValue on purpose: they are never NaN.
        warnings.filterwarnings(
            "ignore", "saving variable .* without any _FillValue", SerializationWarning
        )
        dataset.to_netcdf(
            temporary, engine="h5netcdf", format="NETCDF4", encoding=encoding_for(dataset)
        )
    os.replace(temporary, path)
    return path


def copropagating_offsets(dataset: xr.Dataset) -> np.ndarray:
    """Start row of every sample in the ``copropagating`` table (CF contiguous
    ragged array): the rows of sample ``i`` are ``offsets[i]:offsets[i + 1]``."""
    counts = np.asarray(dataset["copropagating_count"].values, dtype=np.int64)
    return np.concatenate(([0], np.cumsum(counts)))
