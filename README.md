# jetsam

`jetsam` evaluates large banks of 2-D masks on NVIDIA GPUs with Efficient Summation of Arbitrary Masks (ESAM,
[Gupta et al. 2024](https://arxiv.org/abs/2412.10678)). It is written for searches in radio astronomy, where the masks are the tracks of
drifting tones or dispersed pulses, and works for masks of any shape. It runs through [CuPy](https://cupy.dev), and its interface follows
FFTW: describe the problem, make a plan, and execute the plan on each block of data.

```python
import jetsam

bank = jetsam.MaskBank.from_tracks(starts, widths)     # what to sum: arrays of shape (n_mask, n_slice)
plan = jetsam.plan_masks(bank, n_shift=65536)          # how to sum it: timed on your GPU
y = plan(x)                                            # sum it, for each block x of shape (n_slice, n_shift)
```

## Features

- **A planner.** It picks the levels of the ESAM tree to write to memory, the kernel variant of each step and the tile size. Flags
  (`estimate`, `measure`, `patient`) and saved wisdom work as in FFTW.
- **Narrowband technosignature searches.** Straight and accelerating drift, boxcars for signal width combined with correction of drift
  smearing, pulsed beacons and signals with several lines. An adapter takes and returns hyperseti's data and configuration.
- **Spectral kurtosis along tracks** (hyperseti's `ddsk`), which tells steady signals from impulsive ones, for every mask or for the hits.
- **Fast radio burst and single-pulse searches.** Give the observing band and a DM or delay limit, and the DM planner chooses the trials,
  the time resolution of each DM range and the overlap between blocks.
- **Test vectors and benchmarks**, with scripts for Nsight Systems and Nsight Compute.

## Installation

With [pixi](https://pixi.sh), including the CUDA libraries:

```bash
pixi run -e gpu test
```

With [uv](https://docs.astral.sh/uv/), choosing the extra for the CUDA version of your driver:

```bash
uv sync --extra cuda12        # or cuda13
uv run pytest
```

Without a GPU, mask banks, search configurations and DM planning still work.

## Planning a pulse search

```bash
jetsam-dmplan --band askap_low --dm-max 1000
jetsam-dmplan --n-chan 336 --fch1 1439.5 --foff -1 --tsamp 1e-3 --max-delay 2
```

The first of these prints the band, delay and smearing, and a table of DM ranges with their step and time resolution. The same planner is
available in Python as `jetsam.DMPlan`.

## Performance

Time to search one block of data for the best mask at each sample, on an NVIDIA RTX A4500. All three columns use the kernels of this package:
with the planned steps, with every level of the tree as published, and with brute force.

| Problem | Masks | Samples | Planned | Every level | Brute force |
|---|---|---|---|---|---|
| FRB, ESAM(1,1) of the paper, 256 chan | 1000 | 65536 | 14.8 ms | 46.1 ms | 152 ms |
| FRB, 256 chan, 6 boxcar widths | 1000 | 65536 | 15.0 ms | 47.1 ms | 213 ms |
| FRB, 400-800 MHz, 1024 chan | 2222 | 65536 | 113.9 ms | 313.1 ms | 1265 ms |
| Drift, 16 int., unsmeared | 783 | 1048576 | 14.1 ms | 56.3 ms | 34 ms |
| Drift, 16 int., smeared, thinned | 388 | 1048576 | 24.7 ms | 64.5 ms | 68 ms |
| Drift, 128 int., unsmeared | 1455 | 1048576 | 176.9 ms | 525.9 ms | 612 ms |
| Drift and acceleration, 128 int. | 1991 | 524288 | 99.6 ms | 261.5 ms | 964 ms |

On the same drift trials, ESAM evaluated the drift-frequency plane 1.7 to 2.6 times faster than hyperseti's dedoppler kernel. A search that
combines six boxcar widths, smearing correction and `ddsk` was 4.1 to 6.5 times faster with hyperseti's masks, and 2.8 to 5.9 times faster with
the default, exact smearing. The
benchmarks page of the documentation gives the details and explains how to repeat the measurements.

## Repository

| Path | Contents |
|---|---|
| `src/jetsam/` | the package |
| `examples/` | a narrowband search and a pulse search |
| `benchmarks/` | profiling scripts, the comparison with hyperseti, stored results |
| `docs/` | documentation, written as executed notebooks (`pixi run -e docs docs`) |
| `CHANGELOG.md` | changes in each version |
| `tests/` | tests, including a comparison with the original Python implementation |
| `esam/`, `FDMT_tests/` | the original reference implementation of ESAM by its authors |

If you use ESAM in published work, please cite Gupta et al. (2024).
