# GPU kernels

All steps of a plan run through one CUDA kernel that is compiled in several variants. This page explains how it works, how it is
launched, and what limits its speed. It is meant for readers who want to change the kernels or to port them. The source is in
`src/jetsam/kernels/source.py`.

## Gather and sum

The kernel computes rows of the destination. Row $p$ is a sum of shifted rows of the source,

$$
d_p[i] = \sum_j r_{\mathrm{id}(p,j)}\left[i + \mathrm{off}(p,j)\right],
$$

with the row numbers and offsets read from a table. A step between tree levels, the last step to the masks, and brute force all have
this form. Only the first step differs: it reads the input data, which may be integers, convolves them with the 1-D kernels, and
checks the edges of the block.

A thread block handles 256 or 512 consecutive samples of a few rows. Each thread handles two of these samples, so each entry of the
table is read once for two samples.

## Intermediate rows

Products of one level are needed over slightly different ranges of shifts, because every reader applies its own offset. Each
row is stored with exactly the range that its readers need. Reads of intermediate rows then never need a bounds check, and
rows are packed one after another in a pool. Two pools suffice: the steps read one and write the other, in turn.

## Direct and shared variants

Neighbouring rows of the destination often read the same source rows at nearby offsets. The two variants exploit this in different
ways.

- The *direct* variant computes eight rows per block, reads global memory for each term, and leaves the repeated reads to the L1
  cache.
- The *shared* variant forms groups of rows whose distinct source windows fit into shared memory together. The block first copies
  each window there, and then computes all rows of the group from the copy. For binary masks it stores running totals, so that a
  run of ones of any length costs one subtraction.

The planner times both for each step. On the GPU used for the benchmarks the shared variant usually wins for steps that read the
input, and the direct variant for later ones.

## Search for the best mask

With `output='max'` the last step keeps the largest S/N of the rows in a block instead of writing them. A second small kernel then
takes the maximum over blocks. Running sums along the shift axis with widths 1, 2, 4, … are formed in shared memory by
doubling, $S_{2w}[i] = S_w[i] + S_w[i + w]$, so extra widths cause no further reads of global memory. The output plane is never
stored. For large problems this decides whether the search fits into memory at all.

The best mask can also be chosen by S/N times a weight for each mask (`rank`). The weight applies only above a threshold, and all masks above it
rank before all masks below it. The kernel compares a single number: the weighted S/N above the threshold, which is positive, and the S/N minus the
threshold below it, which is not. The second kernel recovers the S/N from this number, so no further array is needed.

## Spectral kurtosis

The spectral kurtosis of a track depends on the sum of its samples and on the sum of their squares. For all masks, the plan is
executed on the power and on its square, and a third kernel combines the two planes. It counts the samples of tracks that leave the
data, and only for shifts near the ends. This costs two evaluations of the tree and memory for one tile of a second plane. It is
limited to masks of one sample per slice, because for wider masks the sum of squares is not a sum over samples.

For the best mask at each shift, or for a list of hits, one thread follows each track and reads only its samples. The cost then does
not depend on the number of masks. This kernel takes sums relative to the first sample of the track. The variance of a strong, steady tone
is a tiny fraction of its squared mean and would otherwise be lost to rounding in single precision.

## Tiles

The shift axis is divided into tiles, and all steps are run for one tile before the next begins. This bounds the memory for
intermediate rows, and it is also faster: for the example of the paper, tiles of 8192 samples took 14.5 ms against 25.4 ms
without tiles (NVIDIA RTX A4500). The pools are then much smaller. Shorter address ranges probably help the caches and address
translation of the GPU, but this has not been confirmed with hardware counters. Very short tiles lose the advantage, because rows
carry margins and each launch has a fixed cost. The planner times several widths.

## Accuracy

Sums are accumulated in single precision. Integer data give exact results as long as sums stay below $2^{24}$. For floating-point data
the tests require agreement with a double-precision reference to a few parts in $10^7$ of the largest output. Because the order of
additions differs between plans, two plans for the same bank can differ in the last digits.

## Profiling

Each step is wrapped in an NVTX range named after its levels, for example `esam level 2 -> level 5`. The script
`benchmarks/profile.sh` runs Nsight Systems and Nsight Compute on a benchmark case. Nsight Compute reads hardware counters, which the NVIDIA
driver reserves for administrators by default. Without that permission the script reports the driver's message and the timeline of
Nsight Systems remains available.
