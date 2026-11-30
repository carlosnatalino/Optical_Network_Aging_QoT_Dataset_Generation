from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import xarray as xr
import yaml

from qot_aging.aging import KIND_AMPLIFIER_REPLACEMENT
from qot_aging.cli import main
from qot_aging.config import DatasetConfig, load_config
from qot_aging.dataset import SCHEMA, copropagating_offsets

from .conftest import SMOKE_CONFIG

SMOKE_CFG = load_config(DatasetConfig, SMOKE_CONFIG)
# SMOKE_FILE = "nobel-eu_140_2_13_2_13_ai10_c2_seed0.nc"


def _generate(directory: Path) -> Path:
    assert main(["generate", "--config", str(SMOKE_CONFIG), "--output-dir", str(directory)]) == 0
    return directory / f"{SMOKE_CFG.file_stem}.nc"


@pytest.fixture(scope="module")
def smoke_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _generate(tmp_path_factory.mktemp("smoke"))


@pytest.fixture(scope="module")
def ds(smoke_file: Path):
    with xr.open_dataset(smoke_file) as dataset:
        yield dataset.load()


def test_run_structure(ds: xr.Dataset) -> None:
    assert ds.attrs["run_status"] == "complete"
    assert ds.attrs["Conventions"] == "CF-1.11, ACDD-1.3"
    assert ds["cycle"].values.tolist() == [0, 1, 2]
    assert ds["phase"].values.tolist() == [
        "bol_saturation",
        "bol_capture",
        "aging_saturation_1",
        "aging_capture_1",
        "aging_saturation_2",
        "aging_capture_2",
    ]
    # Every accepted lightpath of every phase is a sample.
    assert int(ds["phase_samples"].sum()) == int(ds["phase_accepted"].sum()) == ds.sizes["sample"]
    assert np.bincount(ds["sample_phase"].values).tolist() == ds["phase_samples"].values.tolist()
    expected_arrivals = SMOKE_CFG.total_episodes * SMOKE_CFG.episode_length
    assert int(ds["phase_arrivals"].sum()) == ds.attrs["total_arrivals"] == expected_arrivals
    # Two events (fibre + amplifier) every 10 arrivals of the aging phases.
    aging_phase_arrivals = (
        SMOKE_CFG.aging_cycles * SMOKE_CFG.aging_saturation_episodes * SMOKE_CFG.episode_length
    )
    expected_steps = aging_phase_arrivals // SMOKE_CFG.aging_interval
    assert int(ds["phase_aging_events"].sum()) == expected_steps
    assert ds.sizes["aging_event"] == 2 * expected_steps


def test_every_variable_is_documented(ds: xr.Dataset) -> None:
    for name, variable in ds.variables.items():
        assert variable.attrs.get("long_name"), name
        assert variable.attrs.get("description"), name
    for name, spec in SCHEMA.items():
        if spec.units is not None:
            assert ds[name].attrs["units"] == spec.units


def test_ragged_array_is_consistent(ds: xr.Dataset) -> None:
    offsets = copropagating_offsets(ds)
    assert offsets[-1] == ds.sizes["copropagating"]
    parent = ds["copropagating_sample"].values
    assert np.array_equal(
        parent, np.repeat(np.arange(ds.sizes["sample"]), ds["copropagating_count"].values)
    )
    links = ds["copropagating_link"].values
    route_links = ds["route_links"].values
    assert route_links[parent, links].all()  # every row lies on its sample's route
    assert (ds["route_links"].sum("link") == ds["route_hops"]).all()


def test_frequencies_are_packed_exactly(ds: xr.Dataset, smoke_file: Path) -> None:
    start = ds.attrs["frequency_start_hz"]
    slot = ds.attrs["frequency_slot_bandwidth_hz"]
    width = ds["num_slots"] + ds.attrs["qot_extra_slots"]
    expected = start + slot * (ds["slot_start"] + width / 2)
    assert np.array_equal(ds["center_frequency_hz"].values, expected.values)
    assert ds["copropagating_center_frequency_hz"].dtype == np.float64
    with h5py.File(smoke_file) as handle:
        assert handle["center_frequency_hz"].dtype == np.int16
        assert handle["copropagating_center_frequency_hz"].dtype == np.int16
        for name in ("gsnr_db", "route_links", "copropagating_link", "span_noise_figure_db"):
            assert handle[name].compression == "gzip"
            assert handle[name].shuffle


def test_both_gsnr_targets(ds: xr.Dataset) -> None:
    assert ds.attrs["qot_extra_slots"] == 2
    assert np.isfinite(ds["lightpath_gsnr_db"]).all()
    # Different channels: the QoT check is 2 slots wider than the lightpath.
    assert not np.allclose(ds["lightpath_gsnr_db"], ds["gsnr_db"])


def test_aging_state_follows_the_event_log(ds: xr.Dataset) -> None:
    noise = ds["span_noise_figure_db"]
    attenuation = ds["span_attenuation_db_per_km"]
    assert (noise.sel(cycle=0) == 4.5).all() and (attenuation.sel(cycle=0) == 0.2).all()
    assert (noise.diff("cycle") >= 0).all() and (attenuation.diff("cycle") >= 0).all()
    for cycle in (1, 2):
        events = ds.isel(aging_event=np.flatnonzero(ds["aging_event_cycle"].values <= cycle))
        last = {}
        for kind, span, value in zip(
            events["aging_event_kind"].values, events["aging_event_span"].values,
            events["aging_event_value_after"].values, strict=True,
        ):  # fmt: skip
            last[(int(kind), int(span))] = value
        for (kind, span), value in last.items():
            table = attenuation if kind == 0 else noise
            assert table.sel(cycle=cycle, span=span) == pytest.approx(value)
    # Each sample's network state.
    state = noise.sel(cycle=ds["sample_cycle"])
    assert state.sizes == {"sample": ds.sizes["sample"], "span": ds.sizes["span"]}


def test_maintenance_resets_worn_amplifiers(ds: xr.Dataset, tmp_path: Path) -> None:
    config = tmp_path / "maintenance.yml"
    maintenance = {
        "maintenance_interval": 50,
        "maintenance_noise_figure_threshold_db": 4.9,
        "aging_max_noise_figure_db": 4.9,
        "aging_noise_figure_increase_db": [0.4, 0.4],
    }
    config.write_text(
        yaml.safe_dump({**SMOKE_CFG.model_dump(mode="json"), **maintenance}), encoding="utf-8"
    )
    assert main(["generate", "--config", str(config), "--output-dir", str(tmp_path)]) == 0
    cfg = load_config(DatasetConfig, config)
    with xr.open_dataset(tmp_path / f"{cfg.file_stem}.nc") as maintained:
        maintained = maintained.load()
    assert "_mi50_" in cfg.file_stem
    kind = maintained["aging_event_kind"].values
    replaced = kind == KIND_AMPLIFIER_REPLACEMENT
    assert replaced.any()
    assert int(maintained["phase_amplifier_replacements"].sum()) == int(replaced.sum())
    assert (maintained["aging_event_request_index"].values[replaced] % 50 == 0).all()
    assert (maintained["aging_event_value_after"].values[replaced] == 4.5).all()
    # Same aging draws as without maintenance: only the replacements are added.
    assert (kind != KIND_AMPLIFIER_REPLACEMENT).sum() == ds.sizes["aging_event"]
    # Replaying the log (aging and replacements, in order) gives the stored state.
    for cycle in (1, 2):
        events = maintained.isel(
            aging_event=np.flatnonzero(maintained["aging_event_cycle"].values <= cycle)
        )
        last: dict[tuple[str, int], float] = {}
        for k, span, value in zip(
            events["aging_event_kind"].values, events["aging_event_span"].values,
            events["aging_event_value_after"].values, strict=True,
        ):  # fmt: skip
            table = "span_attenuation_db_per_km" if k == 0 else "span_noise_figure_db"
            last[(table, int(span))] = value
        for (table, span), value in last.items():
            assert maintained[table].sel(cycle=cycle, span=span) == pytest.approx(value)


def test_same_seed_same_dataset(ds: xr.Dataset, tmp_path: Path) -> None:
    with xr.open_dataset(_generate(tmp_path)) as again:
        xr.testing.assert_identical(ds.drop_attrs(), again.load().drop_attrs())


def test_calibration_writes_the_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "calibrate",
            "-l",
            "140",
            "-s",
            "100",
            "-ai",
            "10",
            "-bsat",
            "2",
            "-bcap",
            "1",
            "-asat",
            "1",
            "-acyc",
            "10",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    with (tmp_path / "nobel-eu_140_s100_ai10_seed0.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["cycle"] for row in rows] == [str(c) for c in range(11)]
    assert rows[-1]["aging_events_cumulative"] == "100"
    assert "Every 10th cycle" in capsys.readouterr().out


def test_every_arrival_is_recorded_once(ds: xr.Dataset) -> None:
    requests = np.concatenate([ds["request_index"].values, ds["blocked_request_index"].values])
    assert np.array_equal(np.sort(requests), np.arange(ds.attrs["total_arrivals"]))
    # Samples are in time order, with their episode, phase and arrival time.
    assert (np.diff(ds["request_index"].values) > 0).all()
    assert (np.diff(ds["arrival_time"].values) > 0).all()
    assert (ds["sample_episode"] == ds["request_index"] // SMOKE_CFG.episode_length).all()
    first = ds["phase_first_request"].values
    phase_of_request = np.searchsorted(first, ds["request_index"].values, side="right") - 1
    assert np.array_equal(phase_of_request, ds["sample_phase"].values)
    # Blocked requests per phase and reason match the phase statistics.
    for reason, name in ((0, "phase_blocked_resources"), (1, "phase_blocked_qot")):
        phases = ds["blocked_phase"].values[ds["blocked_reason"].values == reason]
        assert np.bincount(phases, minlength=ds.sizes["phase"]).tolist() == ds[name].values.tolist()


def test_captured_flags_the_steady_state_capture_samples(ds: xr.Dataset) -> None:
    ep = SMOKE_CFG.episode_length
    burn_in = SMOKE_CFG.capture_burn_in_episodes
    capture = ds["phase_recorded"].values[ds["sample_phase"].values] == 1
    after_burn_in = (
        ds["sample_episode"].values
        - ds["phase_first_request"].values[ds["sample_phase"].values] // ep
    ) >= burn_in
    assert np.array_equal(ds["captured"].values == 1, capture & after_burn_in)
    # Flagged episodes = capture length minus burn-in, per capture phase (none blocked in smoke).
    flagged_eps = max(0, SMOKE_CFG.bol_capture_episodes - burn_in)
    n_capture_phases = 1 + SMOKE_CFG.aging_cycles  # bol + each aging cycle
    assert int(ds["captured"].sum()) == n_capture_phases * flagged_eps * ep


def test_qot_check_noise_split(ds: xr.Dataset) -> None:
    # 1/GSNR = 1/SNR_ASE + 1/SNR_NLI (linear) for the QoT-checked channel.
    total = 10 * np.log10(1 / (10 ** (-ds["snr_ase_db"] / 10) + 10 ** (-ds["snr_nli_db"] / 10)))
    np.testing.assert_allclose(total, ds["gsnr_db"], atol=1e-6)


def test_no_machine_specific_paths(ds: xr.Dataset) -> None:
    root = str(Path(__file__).resolve().parents[1])
    for name, value in ds.attrs.items():
        assert root not in str(value) and str(Path.home()) not in str(value), name
    scenario = json.loads(ds.attrs["scenario_config_json"])
    assert scenario["topology_dir"] == "optical_networking_gym/topologies"
