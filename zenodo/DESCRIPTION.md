QoT Estimation Dataset under Concept Drift from Network Aging in Optical Networks

The dataset provides simulated quality-of-transmission (QoT) datasets for elastic optical networks under progressive physical layer aging. Fibre attenuation and amplifier noise figure increase over the network lifetime, so the joint distribution of lightpath features and GSNR shifts relative to beginning-of-life (BoL) conditions. The data support research on concept drift in QoT estimation. 

Each '.nc' file holds one continuous stream of lightpath requests: starting from the BoL, then during successive aging cycles with optional amplifier maintenance. Accepted lightpaths are stored with routing, spectrum, network-state, and co-propagating-channel features, and GSNR targets. Blocked requests and aging events are recorded as well.

Files are netCDF-4 (HDF5) with CF-1.11 and ACDD-1.3 metadata and can be opened with xarray
(e.g. xarray.open_dataset). Each file is self-describing: variables carry long_name /
description / units where applicable, and global attributes store the full generation
config, scenario settings, and software versions. For concept drift studies, use samples
with captured == 1 to compare steady-state BoL and aged capture phases.

File names encode the run parameters as
  <topology>_<load>_<bol_sat>_<bol_cap>_<aging_sat>_<aging_cap>_ai<interval>[_mi<maintenance>]_c<cycles>_seed<seed>.nc
for example nobel-eu_140_10_200_50_200_ai100_mi1000_c40_seed0.nc
(short-campaign files omit _mi..., e.g. nobel-eu_140_10_200_50_200_ai100_c1_seed0.nc). 

Campaigns cover Nobel-EU and Germany50 at several loads (one short aging example and longer 40 aging stages). The generator code and configs used to produce these files are in the GitHub repository (commit <TODO: SHA>); this dataset is also documented in README.md bundled with the data.