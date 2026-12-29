"""
radbelt1d.data_loader -- download/parse code for every external data source.
==============================================================================

One submodule per source, each providing download-with-local-cache and
parsing, nothing else (physics/analysis functions that consume the parsed
data stay in their original top-level modules, e.g. `radbelt1d.fixed_mu`,
`radbelt1d.load_rbsp`):

  * `goes`      -- real-time GOES electron flux / Kp (NOAA SWPC JSON)
  * `goes_archive` -- archived GOES-16 to GOES-19 electron flux for past
                   events (NOAA NCEI netCDF)
  * `omni`      -- OMNI2 low-resolution hourly space-weather (NASA SPDF)
  * `rbsp_fesa` -- RBSP ECT-REPT FESA, fixed-energy (local CDFs)
  * `rbsp_fedu` -- RBSP ECT MagEIS+REPT FEDU from probe A or B, with a
                   download-and-cache path (NASA SPDF) alongside the
                   original local-file loader

The FEDU and GOES archive loaders return the package's common
`radbelt1d.spacecraft.SpacecraftFlux`, so either can feed a run.

Like the individual submodules before this package existed, none of this is
re-exported at the top-level `radbelt1d` namespace -- import explicitly,
e.g. `from radbelt1d.data_loader.omni import OMNIData`.
"""
