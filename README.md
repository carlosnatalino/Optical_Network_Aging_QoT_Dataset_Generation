# QoT dataset for concept drift in ageing optical network 

QoT datasets generation tool for lightpath provisioning in time-varying optical network. 
Over the lifetime fibre spans age.
Dataset generation run serves a continuous stream of lightpath requests:
- at the beginning of life (BoL);
- during and after successive aging phases, in which the fibre loss and the amplifier noise figure of random spans increase.

Every established lightpath is recorded with its features and its GSNR, so the
datasets support the study of QoT estimation under domain shift. The simulator is
[optical-networking-gym](https://github.com/carlosnatalino/optical-networking-gym).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a C compiler (the gym builds
Cython extensions). Python 3.14 is selected by `.python-version`.

```bash
uv sync                 # creates .venv, builds the pinned gym, installs everything
uv run pytest           # tests (about 30 s)
```

optical-networking-gym is pinned to an exact commit, 0.4.0 `faa6f98`, in
`pyproject.toml` (`[tool.uv.sources]`) and `uv.lock`, so newer versions of the gym cannot change the datasets. To move the pin, edit `rev` and run
`uv lock --upgrade-package optical-networking-gym`.

## Generating datasets

```bash
uv run qot-aging generate --config configs/dataset/generate_dataset_nobel_eu_140.yml
```

`configs/dataset/` holds the configurations of the study:
- nobel-eu at 100 Erlang
- germany50 at 500 Erlang
- `generate_dataset_nobel_eu_140_small.yml` and `generate_dataset_smoke.yml` for quick runs

Several configurations can run in parallel:

```bash
uv run qot-aging generate --workers 2 --config configs/dataset/generate_dataset_nobel_eu_140.yml configs/dataset/generate_dataset_germany_500.yml
```

Command-line options override the file: `-t`, `-l`, `-s`, `-bsat`, `-bcap`, `-asat`,
`-acap`, `-ai`, `-mi`, `-acyc`, … (see `uv run qot-aging generate --help`). Each run
writes a single netCDF-4 file to `data/datasets/`. The stem encodes the run
parameters:

```text
<topology>_<load>_<bol sat>_<bol cap>_<aging sat>_<aging cap>_ai<interval>_c<cycles>_seed<seed>.nc

nobel-eu_140_10_200_50_200_ai100_c1_seed0.nc
│        │   │  │   │  │   │     │  └─ seed
│        │   │  │   │  │   │     └──── aging_cycles
│        │   │  │   │  │   └────────── aging_interval
│        │   │  │   │  └────────────── aging_capture_episodes
│        │   │  │   └───────────────── aging_saturation_episodes
│        │   │  └───────────────────── bol_capture_episodes
│        │   └──────────────────────── bol_saturation_episodes
│        └──────────────────────────── load (Erlang)
└───────────────────────────────────── topology_name
```

With amplifier maintenance on (see below), `_mi<maintenance_interval>` follows
the aging interval, e.g. `nobel-eu_140_10_200_50_200_ai100_mi1000_c1_seed0.nc`.
Without it the name is unchanged.

### What a run does

All phases run on one continuous request stream. An *episode* is a block of
`episode_length` arrivals.

1. `bol_saturation` (`bol_saturation_episodes`) loads the network. It uses the random-path heuristic.
2. `bol_capture` (`bol_capture_episodes`) runs at BoL, cycle 0. It uses the shortest-path heuristic.
3. For each aging cycle `c = 1 … aging_cycles`:
   - `aging_saturation_c` (`aging_saturation_episodes`): the network ages every `aging_interval` arrivals.
   - `aging_capture_c` (`aging_capture_episodes`): the aged network is static.

**Every arrival of the run is recorded**, in time order. An accepted request
becomes a sample, in every phase; a blocked request goes to the `blocked`
table. The steady-state samples of each cycle carry `captured = 1`: those of the
capture phases, after their first `capture_burn_in_episodes` (11) episodes, on a
static network. Select `ds.captured == 1` to compare BoL with aged networks.

**Heuristics** (k shortest paths, best modulation format, first fit):
1. Paths are tried in k-shortest order, or in random order during BoL saturation.
2. For each path, formats are tried from the most to the least efficient, each at its first free block.
3. The GSNR is checked at that slot only. It must be at least the format threshold plus `qot_margin_db` (2 dB).
   - The check covers the lightpath and two guard slots (`qot_extra_slots: 2`), the GSNR recorded in `gsnr_db`. Set it to 0 to check the lightpath alone.
   - `lightpath_gsnr_db` always holds the GSNR of the established lightpath.
4. A format without a free block moves on to the next path.
5. A blocked request is counted as blocked by QoT if some path had a free block, and by resources otherwise.

**Aging.** Each event changes two spans:
- A random span gets its total fibre loss raised by U(0.01, 0.05) dB.
- Another random span gets its amplifier noise figure raised by U(0.02, 0.05) dB, capped at 5.5 dB.

**Amplifier maintenance (optional, off by default).** With
`maintenance_interval: N` (`-mi N`), at every arrival of an aging saturation
phase whose request index is a multiple of `N`, every amplifier whose noise
figure is at least `maintenance_noise_figure_threshold_db` (5.5 dB) is replaced
by a new one at `maintenance_replacement_noise_figure_db` (4.5 dB, the BoL
value). This resets the amplifier aging. Fibre loss is never repaired, so it
keeps accumulating over the cycles. Maintenance runs right after the aging
event of the same arrival. It does not run in capture phases, which stay static.
It also uses no randomness, so the aging draws are the same with or without it.
Each replacement is logged in `aging_event` (kind `amplifier_replacement`), and
`phase_amplifier_replacements` counts them per phase.

```yaml
# e.g. in a configs/dataset/*.yml file
maintenance_interval: 1000
maintenance_noise_figure_threshold_db: 5.5   # must be <= aging_max_noise_figure_db
maintenance_replacement_noise_figure_db: 4.5 # must be < the threshold
```

The threshold and replacement defaults match the maintenance of the earlier
`optical-rl-gym` experiments, which used `maintenance_interval: 1000`.

The random streams (traffic, aging, random path order) all derive from the
configuration `seed`, so runs are reproducible.

**Physical layer.** The gym's `jocn_benchmark` preset:
- 80 km spans, 0.2 dB/km, 4.5 dB noise figure
- 320 × 12.5 GHz slots, k = 5, bit rates {10, 40, 100, 400} Gb/s
- six formats with SD-FEC thresholds, 0 dBm per channel
- closed-form GN model with the EGN correction and the cross-channel interference of the established lightpaths

All parameters, including the aging ranges, are configuration keys (see
`src/qot_aging/config.py`) and can be set in the YAML config file.

## Load calibration

`calibrate` measures how blocking grows as the network ages, which helps choose
the loads of a study:
1. BoL saturation;
2. one measured BoL phase (cycle 0);
3. `-acyc` cycles of `-asat` episodes in which the network ages every `-ai` arrivals
   (and, with `-mi`, worn amplifiers are replaced; column `amplifier_replacements`).

It prints the table and writes it as CSV to `data/calibration/`:

```bash
uv run qot-aging calibrate -t nobel-eu  -l 140 -s 1000 -ai 10 -bsat 10 -bcap 1 -asat 1 -acyc 60
uv run qot-aging calibrate -t nobel-eu  -l 180 -s 1000 -ai 10 -bsat 10 -bcap 1 -asat 1 -acyc 60
uv run qot-aging calibrate -t nobel-eu  -l 100 -s 1000 -ai 10 -bsat 10 -bcap 1 -asat 1 -acyc 60
uv run qot-aging calibrate -t germany50 -l 500 -s 1000 -ai 10 -bsat 10 -bcap 1 -asat 1 -acyc 60
uv run qot-aging calibrate -t germany50 -l 450 -s 1000 -ai 10 -bsat 10 -bcap 1 -asat 1 -acyc 60
uv run qot-aging calibrate -t germany50 -l 550 -s 1000 -ai 10 -bsat 10 -bcap 1 -asat 1 -acyc 60
# aging rate +-20 %
uv run qot-aging calibrate -t nobel-eu  -l 140 -s 1000 -ai 8  -bsat 10 -bcap 1 -asat 1 -acyc 60
uv run qot-aging calibrate -t nobel-eu  -l 140 -s 1000 -ai 12 -bsat 10 -bcap 1 -asat 1 -acyc 60
uv run qot-aging calibrate -t germany50 -l 500 -s 1000 -ai 8  -bsat 10 -bcap 1 -asat 1 -acyc 60
uv run qot-aging calibrate -t germany50 -l 500 -s 1000 -ai 12 -bsat 10 -bcap 1 -asat 1 -acyc 60
```

`blocking_ratio` is the ratio of blocked requests to arrivals in each cycle.
`av_blocking_rate` is the mean, over the arrivals of the cycle, of the running
blocking rate of the episode.

## The dataset

Open a file with `xarray.open_dataset(path)`. Everything is in the file:
- every variable has `long_name`, `units` and `description`;
- the global attributes hold the validated configuration (`config_json`), the gym scenario (`scenario_config_json`), the topology file, the QoT, heuristic and aging models, and the software versions with the gym commit.

| Dimension | Content |
|---|---|
| `sample` | Every accepted lightpath of the run, in time order, recorded right before it was provisioned. See the variables below. |
| `blocked` | Every blocked request: request index, arrival time, episode, phase, cycle, endpoints, bit rate, reason (resources or QoT), established lightpaths. Together with the samples, every arrival is in the file once. |
| `copropagating` | CF contiguous ragged array of the established channels on the sample's route. One row per channel and per shared link, from the source. The rows of sample `i` are `offsets[i]:offsets[i+1]`, with `offsets = [0, *cumsum(copropagating_count)]` (`qot_aging.dataset.copropagating_offsets`). |
| `cycle` | Network state during the capture phase of each cycle (static): `span_attenuation_db_per_km` and `span_noise_figure_db`. `ds.span_noise_figure_db.sel(cycle=ds.sample_cycle)` gives the network of every sample outside the aging phases. During an aging phase the network changes at every aging event; replay `aging_event` up to the sample's `request_index` to get it. |
| `node`, `link`, `span`, `path`, `modulation` | The network: degrees and coordinates; link endpoints, length and spans; span lengths; the k-shortest paths (nodes and links); format efficiency and threshold. |
| `aging_event` | Every aging event: request index, cycle, kind (fibre loss, amplifier NF, or amplifier replacement by maintenance), span, value before and after, and whether it was applied. |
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
- netCDF-4 (HDF5) through h5netcdf, with CF-1.11 and ACDD-1.3 metadata. It is one file, readable by xarray, the netCDF tools, MATLAB, R and Julia.
- Deflate level 5 with byte shuffle. This is the only compression every netCDF-4/HDF5 reader supports without plugins.
- The smallest exact integer types. int8 flags stand in for booleans.
- Centre frequencies are stored as int16 with CF `scale_factor`/`add_offset`. This is exact, because they lie on a 6.25 GHz grid, and readers unpack them to Hz.

## Exploring a dataset (notebook)

`notebooks/explore_dataset.ipynb` is a guided tour of a dataset file. It shows:
- how to open the file and navigate its tables;
- every variable with its description and units;
- the dataset statistics of the JOCN 2024 Optical Networking Gym article per cycle: blocking, GSNR, modulation-format shares;
- physical-layer views, and maps of link usage and aging;
- time series of the whole run, computed from every sample and blocked request: blocking, load, GSNR, per-format GSNR, format mix, free spectrum and the aging state (replayed from the event log);
- the BoL → aged domain shift, including the error of a BoL-trained QoT model over time;
- an overview of all datasets and of the calibration curves.

```bash
uv sync --group notebook
uv run --group notebook jupyter lab notebooks/explore_dataset.ipynb
```

The first code cell selects:
- the dataset (`DATASET`);
- the formats the figures are saved in (`FIGURE_FORMATS`, e.g. `("png", "pdf")`, or `()` to only show them);
- the smoothing of the time series (`ROLLING_EPISODES`).

Figures go to `data/figures/<dataset>/`. The notebook is checked in without cell
outputs. `data/` is gitignored and starts empty, so generate a dataset before
running the notebook (default:
`data/datasets/nobel-eu_140_10_200_50_200_ai100_c1_seed0.nc`, see naming above):

```bash
uv run qot-aging generate --config configs/dataset/generate_dataset_nobel_eu_140.yml
```

To execute from the CLI without rewriting the tracked notebook, write the
executed copy under `data/notebooks/`:

```bash
uv run --group notebook jupyter nbconvert \
  --to notebook --execute --output-dir data/notebooks \
  notebooks/explore_dataset.ipynb
```

To clear outputs again after a local interactive run:

```bash
uv run --group notebook jupyter nbconvert \
  --ClearOutputPreprocessor.enabled=True \
  --to notebook --inplace \
  notebooks/explore_dataset.ipynb
```

## Layout

```text
configs/dataset/      run configurations
notebooks/            dataset exploration notebook
src/qot_aging/ config, network, policies, aging, runner, features, dataset, generate, calibrate, cli
tests/                pytest suite
data/                 outputs (not versioned)
```

## License

GPL-3.0-or-later, as optical-networking-gym. See `LICENSE`.


## Development
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest