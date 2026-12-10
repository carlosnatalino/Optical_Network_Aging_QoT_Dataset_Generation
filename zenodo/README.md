# QoT Estimation Dataset under Concept Drift from Network Aging in Optical Networks

Simulated quality-of-transmission (QoT) samples for elastic optical networks under progressive physical-layer aging. Fibre attenuation and amplifier noise figure increase over the network lifetime, so the joint distribution of lightpath features and GSNR shifts relative to beginning-of-life (BoL) conditions. The data support research on concept drift in QoT estimation.

Each `.nc` file holds one continuous stream of lightpath requests: BoL saturation and capture, then successive aging cycles (optional amplifier maintenance). Accepted lightpaths are stored with routing, spectrum, network-state, and co-propagating-channel features plus GSNR targets; blocked requests and aging events are recorded as well.

## Layout



```text
*.nc               netCDF-4 runs (see campaigns below)
README.md          this file
DESCRIPTION.md     Zenodo abstract text
LICENSE            Creative Commons Attribution 4.0 International
SHA256SUMS         checksums of the .nc files
```

Campaigns:

- Short load matrix: `aging_cycles = 1`, maintenance off (`_c1_`, no `_mi...`), e.g. `nobel-eu_140_10_200_50_200_ai100_c1_seed0.nc`
- Long campaign: `aging_cycles = 40`, `maintenance_interval = 1000` (`_mi1000_c40_`), plus aging-rate variants at nobel-eu load 100 (`ai80` / `ai120`)

Topologies and loads (SNDlib [1], loaded via optical-networking-gym):

- Nobel-EU (28 nodes, 41 links): 60 / 100 / 140 Erlang
- Germany50 (50 nodes, 88 links): 400 / 450 / 500 Erlang

## File naming

Each run is one netCDF-4 file. The stem encodes the configuration:

```text
<topology>_<load>_<bol_sat>_<bol_cap>_<aging_sat>_<aging_cap>_ai<interval>[_mi<maintenance>]_c<cycles>_seed<seed>.nc

nobel-eu_140_10_200_50_200_ai100_mi1000_c40_seed0.nc
|        |   |  |   |  |   |     |      |  +- seed
|        |   |  |   |  |   |     |      +---- aging_cycles
|        |   |  |   |  |   |     +----------- maintenance_interval (omitted when off)
|        |   |  |   |  |   +----------------- aging_interval
|        |   |  |   |  +--------------------- aging_capture_episodes
|        |   |  |   +------------------------ aging_saturation_episodes
|        |   |  +---------------------------- bol_capture_episodes
|        |   +------------------------------- bol_saturation_episodes
|        +----------------------------------- load (Erlang)
+-------------------------------------------- topology_name
```

Short-campaign files omit `_mi...` (maintenance off), e.g. `nobel-eu_140_10_200_50_200_ai100_c1_seed0.nc`.
## How to open

```python
import xarray as xr

ds = xr.open_dataset("nobel-eu_140_10_200_50_200_ai100_mi1000_c40_seed0.nc")
# Steady-state BoL and aged capture samples (skip burn-in):
steady = ds.sel(sample=ds.captured == 1)
```

Files are netCDF-4 (HDF5) with CF-1.11 and ACDD-1.3 metadata, deflate level 5 and byte shuffle. Readable with xarray, netCDF tools, MATLAB, R, and Julia. Centre frequencies use CF `scale_factor` / `add_offset` and unpack to Hz on open with CF-aware readers.

## What is in a file

Everything needed to interpret a run is inside the file:

- Variables have `long_name` and `description`; most also have `units`.
- Global attributes include the validated config (`config_json`), gym scenario (`scenario_config_json`), topology, QoT / heuristic / aging models, and software versions (including the optical-networking-gym commit).

Main dimensions:

| Dimension | Content |
|---|---|
| `sample` | Accepted lightpaths in time order (features + GSNR targets) |
| `blocked` | Blocked requests (resources or QoT) |
| `copropagating` | Co-propagating channels per sample (CF contiguous ragged array) |
| `cycle` | Frozen span state after each saturation (BoL = cycle 0) |
| `aging_event` | Fibre loss, amplifier NF aging, and amplifier replacements |
| `phase` | Phase summary (arrivals, blocking, GSNR range, ...) |
| `node`, `link`, `span`, `path`, `modulation` | Network and format tables |

For concept-drift studies, compare BoL and aged samples with `captured == 1`.

## Provenance

- Simulator: [optical-networking-gym](https://github.com/carlosnatalino/optical-networking-gym), pinned to `faa6f98`.
- Physical layer: gym `jocn_benchmark` preset (closed-form GN model with EGN correction).

## Citing this dataset

Use case originates from this paper: 

> P. Lechowicz, C. Natalino and P. Monti, "Addressing Domain Shift with Sequential Transfer Learning and Residual Compensation for QoT Estimation in Optical Networks," in IEEE Transactions on Network and Service Management, doi: 10.1109/TNSM.2026.3760057. [Author's version](https://research.chalmers.se/publication/555563/file/555563_Fulltext.pdf)

```bibtex
@ARTICLE{2026_Lechowicz_AdressingDomainShift,
  author={Lechowicz, Piotr and Natalino, Carlos and Monti, Paolo},
  journal={IEEE Transactions on Network and Service Management}, 
  title={Addressing Domain Shift with Sequential Transfer Learning and Residual Compensation for QoT Estimation in Optical Networks}, 
  year={2026},
  doi={10.1109/TNSM.2026.3760057}}
```

Tool used to generate the dataset:

> C. Natalino et al., "Optical Networking Gym: an open-source toolkit for resource assignment problems in optical networks," *J. Opt. Commun. Netw.*, vol. 16, no. 12, pp. G40-G51, Dec. 2024, doi: 10.1364/JOCN.532850. [Author's version](https://research.chalmers.se/publication/543769/file/543769_Fulltext.pdf)

```bibtex
@ARTICLE{2024_Natalino_OpticalNetworkingGym,
  author={Natalino, Carlos and Magalhaes, Talles and Arpanaei, Farhad and Lobato, Fabricio R. L. and Costa, Joao C. W. A. and Hernandez, Jose Alberto and Monti, Paolo},
  journal={Journal of Optical Communications and Networking}, 
  title={Optical Networking Gym: an open-source toolkit for resource assignment problems in optical networks}, 
  year={2024},
  volume={16},
  number={12},
  pages={G40-G51},
  doi={10.1364/JOCN.532850}}
```

## Related publications

[1] S. Orlowski, M. Pioro, A. Tomaszewski, and R. Wessaly, "SNDlib 1.0--Survivable Network Design Library," *Networks*, vol. 55, no. 3, pp. 276-286, 2010, doi: 10.1002/net.20371.

## License

This dataset is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0). See `LICENSE`.
