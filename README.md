# QoT optical network aging dataset generation

Tool to generate QoT datasets for lightpath provisioning under network aging. 
Fibre loss and amplifier noise figures increase over the network lifetime.
Each run serves a continuous stream of lightpath requests:

- at the beginning of life (BoL);
- during and after successive aging phases, when fibre loss and amplifier noise figure rise on random spans.

Every established lightpath is recorded with its features and GSNR, for studying QoT estimation under concept drift. 
The simulator is [optical-networking-gym](https://github.com/carlosnatalino/optical-networking-gym) [1].
The generated dataset was used to run simulations in [2].

Published datasets: [10.5281/zenodo.25054705](https://doi.org/10.5281/zenodo.25054705).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a C compiler (the gym builds Cython extensions). 
Python 3.14 is selected by `.python-version`.

```bash
uv sync                 # .venv + pinned optical-networking-gym
uv run pytest           # smoke test
```

optical-networking-gym is pinned to an exact commit, `faa6f98`, in
`pyproject.toml` (`[tool.uv.sources]`) and `uv.lock`, so newer versions of the gym cannot change the datasets. To move the pin, edit `rev` and run `uv lock --upgrade-package optical-networking-gym`.

## Generating datasets

```bash
uv run qot-aging generate --config configs/dataset/tnsm_2026_short/generate_dataset_nobel_eu_140.yml
```

`configs/dataset/tnsm_2026_short/` holds the short load matrix (`aging_cycles: 1`, maintenance off → `data/datasets/tnsm_2026_short/`):

- nobel-eu at 60 / 100 / 140  Erlang
- germany50 at 400 / 450 / 500 Erlang

`configs/dataset/tnsm_2026_long/` is the long campaign aligned with the TNSM evaluation aging budget (`aging_cycles: 40`, `maintenance_interval: 1000`, same sat/cap lengths). Outputs go to `data/datasets/tnsm_2026_long/`. The main matrix uses `aging_interval: 100` (`d100`); `nobel_eu_100_ai80` / `ai120` are a thin aging-rate arm at one load.

`generate_dataset_nobel_eu_140_small.yml` and `generate_dataset_smoke.yml` stay at `configs/dataset/` for quick runs.

Several configurations can run in parallel:

```bash
uv run qot-aging generate --workers 2 \
  --config configs/dataset/tnsm_2026_short/*.yml

uv run qot-aging generate --workers 2 \
  --config configs/dataset/tnsm_2026_long/*.yml
```

CLI flags override the YAML (`uv run qot-aging generate --help`). Parameter meanings and defaults are in `src/qot_aging/config.py`. Each run writes a single netCDF-4 file under `output_dir` (default `data/datasets/`). The stem encodes the run parameters:

```text
<topology>_<load>_<bol sat>_<bol cap>_<aging sat>_<aging cap>_ai<interval>[_mi<maintenance>]_c<cycles>_seed<seed>.nc

nobel-eu_140_10_200_50_200_ai100_mi1000_c1_seed0.nc
│        │   │  │   │  │   │     │      │  └─ seed
│        │   │  │   │  │   │     │      └──── aging_cycles
│        │   │  │   │  │   │     └─────────── maintenance_interval (optional; omitted when off)
│        │   │  │   │  │   └───────────────── aging_interval
│        │   │  │   │  └───────────────────── aging_capture_episodes
│        │   │  │   └──────────────────────── aging_saturation_episodes
│        │   │  └──────────────────────────── bol_capture_episodes
│        │   └─────────────────────────────── bol_saturation_episodes
│        └─────────────────────────────────── load (Erlang)
└──────────────────────────────────────────── topology_name
```

### What a run does

All phases run on one continuous request stream. An *episode* is a block of `episode_length` arrivals.

1. `bol_saturation` (`bol_saturation_episodes`) loads the network (random-path heuristic).
2. `bol_capture` (`bol_capture_episodes`) runs at BoL, cycle 0 (shortest-path heuristic).
3. For each aging cycle `c = 1 … aging_cycles` (shortest-path heuristic):
   - `aging_saturation_c` (`aging_saturation_episodes`): the network ages every `aging_interval` arrivals.
   - `aging_capture_c` (`aging_capture_episodes`): the aged network is static.

```text
bol_sat -> bol_cap -> [ aging_sat_c -> aging_cap_c ] x aging_cycles
                         ^ ages every aging_interval
```

**Every arrival of the run is recorded**, in time order. 
An accepted request becomes a sample, in every phase; a blocked request goes to the `blocked` table. 
Inside each capture phase, the first `capture_burn_in_episodes` (default 11) episodes are still settling after the previous phase (`captured = 0`); later samples on the static network are flagged `captured = 1` (steady state). 
Use `ds.captured == 1` to compare BoL with aged networks.

**Heuristics (RMSA)** — k shortest paths, best modulation format, first fit:

1. Paths are tried in k-shortest order (or in random order during BoL saturation).
2. For each path, formats are tried from the most to the least efficient, each at its first free block.
3. The GSNR is checked at that slot only. It must be at least the modulation format threshold plus `qot_margin_db` (default 2 dB).
   - The check covers the lightpath and two guard slots (`qot_extra_slots: 2` by default), the GSNR recorded in `gsnr_db`. Set it to 0 to check the lightpath alone.
   - `lightpath_gsnr_db` always holds the GSNR of the established lightpath.
4. A modulation format without a free block moves on to the next path.
5. A blocked request is counted as blocked by QoT if some path had a free block, and by resources otherwise.

**Aging.** During `aging_saturation`, every `aging_interval` arrivals one aging
step fires. Each step changes two independently drawn spans (uniform link,
then uniform span of that link; both draws may hit the same span):

- Fibre loss: total loss raised by U(`aging_attenuation_increase_db`) dB (default 0.01–0.05).
- Amplifier NF: raised by U(`aging_noise_figure_increase_db`) dB (default 0.02–0.05),
up to `aging_max_noise_figure_db` (default 5.5); amplifiers already at the maximum are skipped.

Aging accumulates over the cycles; capture phases do not age the network.

Each such step is stored as two `aging_event` rows (fibre and amplifier; NF may be skipped at the cap).

**Amplifier maintenance (optional;** `maintenance_interval: 0` **disables it).**
With `maintenance_interval: N` (`-mi N`), at every arrival of an aging saturation phase whose request index is a multiple of `N`, every amplifier whose noise figure is at least `maintenance_noise_figure_threshold_db` (default 5.5 dB) is replaced by a new one at `maintenance_replacement_noise_figure_db` (default 4.5 dB, the `jocn_benchmark` BoL NF). 
This resets the amplifier aging. Fibre loss is never repaired, so it keeps accumulating over the cycles. Aging and maintenance use separate intervals; when both fire on the same arrival, aging runs first, then maintenance. 
It does not run in capture phases, which stay static.
Each replacement is logged in `aging_event` (kind `amplifier_replacement`).

```yaml
# e.g. in a configs/dataset/*.yml file
maintenance_interval: 1000
maintenance_noise_figure_threshold_db: 5.5   # must be <= aging_max_noise_figure_db
maintenance_replacement_noise_figure_db: 4.5 # must be < the threshold
```

The random streams (traffic, aging, random path order) all derive from the configuration `seed`, so runs are reproducible.

**Physical layer.** The gym's `jocn_benchmark` preset:

- 80 km spans, 0.2 dB/km, 4.5 dB noise figure
- 320 × 12.5 GHz slots, k = 5, bit rates {10, 40, 100, 400} Gb/s
- six formats with SD-FEC thresholds, 0 dBm per channel
- closed-form GN model with the EGN correction and the cross-channel interference of the established lightpaths

All parameters, including the aging ranges, are configuration keys (see
`src/qot_aging/config.py`) and can be set in the YAML config file.

## Load calibration

`calibrate` measures how blocking grows as the network ages (to choose study loads).
Pass flags to `qot-aging calibrate`. Phases:

1. BoL saturation;
2. one measured BoL phase (cycle 0);
3. `-acyc` cycles of `-asat` episodes aging every `-ai` arrivals

   (with `-mi`, worn amplifiers are replaced; CSV column `amplifier_replacements`).
      There is no capture phase (unlike `generate`).

Writes a table to `data/calibration/` (stem encodes topology, load, episode length,
`ai`, optional `mi`, and seed). Cheap probe (short phases, many cycles):

```bash
uv run qot-aging calibrate -t nobel-eu -l 140 -s 1000 -ai 100 -bsat 10 -bcap 1 -asat 1 -acyc 60

uv run qot-aging calibrate -t germany50 -l 450 -s 1000 -ai 100 -bsat 10 -bcap 1 -asat 1 -acyc 60

```

Sweep load, topology, or aging rate by changing `-l`, `-t`, and `-ai`.
CLI flags: `uv run qot-aging calibrate --help`; parameters: `src/qot_aging/config.py`.

In the created table:

- `blocking_ratio` is the ratio of blocked requests to arrivals in each cycle.
- `av_blocking_rate` is the mean, over the arrivals of the cycle, of the running blocking rate of the episode.
- `aging_steps` / `aging_steps_cumulative` count aging steps.

Use short phases and many `-acyc` cycles to probe blocking cheaply; pick study loads
(and aging depth) from the CSV, then run `generate` (e.g. `tnsm_2026_short` or
`tnsm_2026_long`) with longer capture phases.

## The dataset

Open a file with `xarray.open_dataset(path)`. Everything is in the file:

- every variable has `long_name` and `description`; most also have `units` (omitted when dimensionless or mixed, e.g. phase labels);
- the global attributes hold the validated configuration (`config_json`), the gym scenario (`scenario_config_json`), the topology file, the QoT, heuristic and aging models, and the software versions with the gym commit.

| Dimension | Content |
|---|---|
| `sample` | Every accepted lightpath of the run, in time order, recorded right before it was provisioned. See the variables below. |
| `blocked` | Every blocked request: request index, arrival time, episode, phase, cycle, endpoints, bit rate, reason (resources or QoT), established lightpaths. Together with the samples, every arrival is in the file once. |
| `copropagating` | For each sample: one row per established lightpath on each link of the route (links from the source). A lightpath on several hops appears several times. Slice with `copropagating_count` / `qot_aging.dataset.copropagating_offsets`. |
| `cycle` |  Frozen span state after each saturation (`span_attenuation_db_per_km`, `span_noise_figure_db`): cycle 0 = BoL, cycle c ≥ 1 = after aging saturation c. Use for capture / BoL samples (`sel(cycle=sample_cycle)`). Not a per-arrival history — during aging saturation, rebuild state from `aging_event` up to `request_index`. |
| `node`, `link`, `span`, `path`, `modulation` | The network: degrees and coordinates; link endpoints, length and spans; span lengths; the k-shortest paths (nodes and links); format efficiency and threshold. |
| `aging_event` | Every aging event: request index, cycle, kind (fibre loss, amplifier NF, or amplifier replacement by maintenance), span, value before and after, and whether it was applied (`applied` is false only for skipped NF aging at the cap; maintenance logs one row per replaced amplifier.). |
| `phase` | Every phase of the run: kind, cycle, heuristic, arrivals, accepted, blocked by resources and by QoT, aging events, amplifier replacements, samples, GSNR range. |

Variables of the `sample` dimension:

| Group | Variables |
|---|---|
| Identifiers (coordinates) | `request_index`, `arrival_time`, `sample_episode`, `sample_phase`, `sample_cycle`, `captured` |
| Request | `source`, `destination`, `bit_rate_gbps` |
| Route | `path_id`, `route_rank`, `route_reversed`, `route_length_km`, `route_link_length_{mean,min,max}_km`, `route_hops`, `route_spans`, `route_links` (sample × link mask) |
| Spectrum | `center_frequency_hz`, `slot_start`, `num_slots`, `spectral_efficiency`, `modulation_index` |
| Network | `active_lightpaths`, `source_degree`, `destination_degree`, `route_free_slot_ratio_{min,max,mean,std}` (fraction of free slots on the route links before provisioning, guard slots counted as free) |
| Co-propagating channels | `copropagating_count` |
| Targets | `gsnr_db` and `gsnr_margin_db` (the GSNR of the QoT check), `snr_ase_db` and `snr_nli_db` (its ASE-only and NLI-only parts), and `lightpath_gsnr_db` (the GSNR of the established lightpath itself) |

**File format.**

- netCDF-4 (HDF5) through h5netcdf, with CF-1.11 and ACDD-1.3 metadata.data It is one file, readable by xarray, the netCDF tools, MATLAB, R and Julia.
- Deflate level 5 with byte shuffle. This is the only compression every netCDF-4/HDF5 reader supports without plugins.
- The smallest exact integer types. int8 flags stand in for booleans; enums use CF `flag_values` / `flag_meanings`.
- `copropagating` is stored as a CF contiguous ragged array keyed by `copropagating_count`.
- Centre frequencies are stored as int16 with CF `scale_factor`/`add_offset` (6.25 GHz grid); xarray and other CF readers unpack them to Hz on open.

## Exploring a dataset (notebook)

Start with `notebooks/quickstart_dataset.ipynb`: open a file, list the tables, pick one accepted lightpath, follow its route and co-propagating channels.

`notebooks/explore_dataset.ipynb` is the full tour (variable catalog; per-cycle blocking, GSNR and modulation format stats as in the JOCN 2024 gym paper [1]; physical-layer views; time series; BoL -> aged network; calibration overview). Figures from
that notebook go to `data/figures/<dataset>/`.

```bash
uv sync --group notebook
uv run --group notebook jupyter lab notebooks/quickstart_dataset.ipynb
```

Both notebooks are checked in without cell outputs. `data/` is gitignored and starts empty. 

To use either notebook, generate a dataset first (default path matches
`generate_dataset_nobel_eu_140.yml`):

```bash
uv run qot-aging generate --config configs/dataset/tnsm_2026_short/generate_dataset_nobel_eu_140.yml
```

To execute without overwriting a tracked notebook:

```bash
uv run --group notebook jupyter nbconvert \
  --to notebook --execute --output-dir data/notebooks \
  notebooks/quickstart_dataset.ipynb
```

## Layout

```text
configs/dataset/     smoke / small YAML; study folders below
  tnsm_2026_short/   short load-matrix generate YAML (c1, no maintenance)
  tnsm_2026_long/    long campaign (c40, mi1000) + aging-rate arm
notebooks/           quickstart + full exploration
src/qot_aging/       package (CLI: generate, calibrate)
tests/               pytest suite
data/                outputs (gitignored)
  datasets/
    tnsm_2026_short/ .nc from the short campaign
    tnsm_2026_long/  .nc from the long campaign
  calibration/       CSVs from calibrate
  figures/           plots from explore_dataset
  notebooks/         executed notebook copies
```

## License

GPL-3.0-or-later. See `LICENSE`.

## Development

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Strip notebook outputs before committing:

```bash
uv run --group notebook jupyter nbconvert \
  --ClearOutputPreprocessor.enabled=True \
  --inplace notebooks/quickstart_dataset.ipynb notebooks/explore_dataset.ipynb
```

## References

[1] C. Natalino et al., "Optical Networking Gym: an open-source toolkit for resource assignment problems in optical networks," in Journal of Optical Communications and Networking, vol. 16, no. 12, pp. G40-G51, December 2024, doi: 10.1364/JOCN.532850. 

[2] P. Lechowicz, C. Natalino and P. Monti, "Addressing Domain Shift with Sequential Transfer Learning and Residual Compensation for QoT Estimation in Optical Networks," in IEEE Transactions on Network and Service Management, doi: 10.1109/TNSM.2026.3760057