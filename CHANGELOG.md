# Changelog

Notable changes to `jetsum` are recorded here, newest first. Versions follow [semantic versioning](https://semver.org).

## 0.4.0 (2026-12-24)

### Changed

- **The package is now called `jetsum`**, because `jetsam` belongs to an unrelated project on PyPI. It was `jetsam` in version 0.3.0 and `cuesam` before
  that, and the entries below use those names. Nothing else changed. To update:
  - replace `import jetsam` with `import jetsum`, and reinstall, since the old package is not removed automatically;
  - the commands are now `jetsum-dmplan`, `jetsum-testvectors` and `jetsum-bench`;
  - make wisdom files again, because those written under the old names are rejected.

## 0.3.0 (2026-12-23)

### Changed

- **The package is now called `jetsam`**; it was `cuesam` up to version 0.2.0, and the entries below use that name. Nothing else changed. To update:
  - replace `import cuesam` with `import jetsam`, and reinstall, since the old package is not removed automatically;
  - the commands are now `jetsam-dmplan`, `jetsam-testvectors` and `jetsam-bench`;
  - make wisdom files again, because those written by `cuesam` are rejected.

## 0.2.0 (2026-12-23)

### Added

- **Spectral kurtosis along tracks**, hyperseti's `ddsk`. `EsamPlan.kurtosis` gives it for every mask or for the best mask at each shift, and
  `cuesam.kurtosis_at` for a list of hits. The values agree with those of hyperseti's kernel, up to the edges of the band.
- **`matched` preset**, a search strategy that combines boxcars for signal width with correction of drift smearing, as in hyperseti's
  matched filter. One pass covers all widths. With `ddsk` it was 4.1 to 6.5 times faster than hyperseti's kernels on an RTX A4500.
- `NarrowbandConfig.smearing='boxcar'`: hyperseti's smearing correction, a boxcar as wide as the drift in one integration.
- `NarrowbandConfig.rank='mean'`: choose the best trial by S/N per root smearing channel, so that signals wider than every boxcar are not reported at
  the highest drift rate. `plan_masks` accepts the weights of any bank as `rank`, with `rank_threshold`.
- `NarrowbandConfig.kurtosis`: report the spectral kurtosis of each hit, along hyperseti's one-channel track (`'track'`) or over the whole mask (`'mask'`).
- `cuesam.hyperseti.dedoppler`: arguments `kernel='ddsk'` and `boxcar_size`. `search_hits` adds a `ddsk` column.
- `MaskBank.widened`: masks convolved with a boxcar.
- `benchmarks/compare_hyperseti.py` also times `ddsk` and the matched filter.
- This changelog.

### Changed

- `cuesam.hyperseti.config_from_hyperseti` reads `dedoppler.kernel`. hyperseti's defaults therefore add a `ddsk` column to hit tables.
- `apply_smearing_corr` still selects exact smearing, and now also `rank='mean'`. Set `smearing: boxcar` in the `esam` section to reproduce hyperseti's S/N,
  or `rank: snr` and `kurtosis: null` for the behaviour of version 0.1.0.

## 0.1.0 (2026-12-23)

First version of the package.

- GPU kernels for Efficient Summation of Arbitrary Masks (ESAM, Gupta et al. 2024), run through CuPy.
- An FFTW-style planner that chooses the tree levels to write to memory, the kernel variant of each step and the tile size, with saved wisdom.
- Narrowband searches (`NarrowbandConfig`) with straight and curved drift, drift smearing, pulsed beacons and several lines, and an adapter for hyperseti.
- Dispersed pulse searches (`FRBConfig`) with a planner for DM trials, time resolution and block overlap, also as the command `cuesam-dmplan`.
- Test vectors, benchmarks, profiling scripts and documentation.
