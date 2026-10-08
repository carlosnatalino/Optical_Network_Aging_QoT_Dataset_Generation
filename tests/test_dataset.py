from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import xarray as xr

from tnsm_domainshift.cli import main
from tnsm_domainshift.dataset import SCHEMA, copropagating_offsets

from .conftest import SMOKE_CONFIG

SMOKE_FILE = "nobel-eu_140_2_13_2_13_ai10_c2_seed0.nc"


def _generate(directory: Path) -> Path:
    assert main(["generate", "--config", str(SMOKE_CONFIG), "--output-dir", str(directory)]) == 0
    return directory / SMOKE_FILE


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
    assert int(ds["phase_arrivals"].sum()) == ds.attrs["total_arrivals"] == 4_500
    # Two events (fibre + amplifier) every 10 arrivals of the aging phases.
    assert ds.sizes["aging_event"] == 2 * int(ds["phase_aging_events"].sum()) == 2 * 2 * 20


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
            "-esb",
            "2",
            "-eb",
            "1",
            "-ea",
            "1",
            "-na",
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
    assert (ds["sample_episode"] == ds["request_index"] // 100).all()
    first = ds["phase_first_request"].values
    phase_of_request = np.searchsorted(first, ds["request_index"].values, side="right") - 1
    assert np.array_equal(phase_of_request, ds["sample_phase"].values)
    # Blocked requests per phase and reason match the phase statistics.
    for reason, name in ((0, "phase_blocked_resources"), (1, "phase_blocked_qot")):
        phases = ds["blocked_phase"].values[ds["blocked_reason"].values == reason]
        assert np.bincount(phases, minlength=ds.sizes["phase"]).tolist() == ds[name].values.tolist()


def test_captured_flags_the_steady_state_capture_samples(ds: xr.Dataset) -> None:
    capture = ds["phase_recorded"].values[ds["sample_phase"].values] == 1
    after_warmup = (
        ds["sample_episode"].values
        - ds["phase_first_request"].values[ds["sample_phase"].values] // 100
    ) >= 11
    assert np.array_equal(ds["captured"].values == 1, capture & after_warmup)
    # 2 flagged episodes (13 - 11 warm-up) of 100 arrivals in each capture phase, none blocked.
    assert int(ds["captured"].sum()) == 3 * 200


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
