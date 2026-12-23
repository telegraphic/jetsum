# Changelog

Notable changes to `cuesam` are recorded here, newest first. Versions follow [semantic versioning](https://semver.org).

## 0.2.0 (unreleased)

### Added

- **Spectral kurtosis along tracks**, hyperseti's `ddsk`. `EsamPlan.kurtosis` gives it for every mask or for the best mask at each shift, and
  `cuesam.kurtosis_at` for a list of hits. The values agree with those of hyperseti's kernel, up to the edges of the band.
- **`matched` preset**, a search strategy that combines boxcars for signal width with correction of drift smearing, as in hyperseti's
  matched filter. One pass covers all widths. With `ddsk` it was 4.1 to 6.6 times faster than hyperseti's kernels on an RTX A4500.
- `NarrowbandConfig.smearing='boxcar'`: hyperseti's smearing correction, a boxcar as wide as the drift in one integration.
- `NarrowbandConfig.rank='mean'`: choose the best trial by S/N per root smearing channel, so that signals wider than every boxcar are not reported at
  the highest drift rate. `plan_masks` accepts the weights of any bank as `rank`, with `rank_threshold`.
- `NarrowbandConfig.kurtosis`: report the spectral kurtosis of each hit, along hyperseti's one-channel track (`'track'`) or over the whole mask (`'mask'`).
- `cuesam.hyperseti.dedoppler`: arguments `kernel='ddsk'` and `boxcar_size`. `search_hits` adds a `ddsk` column.
- `MaskBank.widened`: masks convolved with a boxcar.
- `benchmarks/compare_hyperseti.py` also times `ddsk` and the matched filter.
- This changelog.

### Changed

- `cuesam.hyperseti.config_from_hyperseti` now translates `apply_smearing_corr` to hyperseti's own correction (`smearing='boxcar'`, `rank='mean'`) instead of
  exact smearing, and reads `dedoppler.kernel`. hyperseti's defaults therefore add a `ddsk` column to hit tables. To keep the masks of version 0.1.0, put
  `smearing: true`, `rank: snr` and `kurtosis: null` in the `esam` section.

## 0.1.0 (2026-12-23)

First version of the package.

- GPU kernels for Efficient Summation of Arbitrary Masks (ESAM, Gupta et al. 2024), run through CuPy.
- An FFTW-style planner that chooses the tree levels to write to memory, the kernel variant of each step and the tile size, with saved wisdom.
- Narrowband searches (`NarrowbandConfig`) with straight and curved drift, drift smearing, pulsed beacons and several lines, and an adapter for hyperseti.
- Dispersed pulse searches (`FRBConfig`) with a planner for DM trials, time resolution and block overlap, also as the command `cuesam-dmplan`.
- Test vectors, benchmarks, profiling scripts and documentation.
