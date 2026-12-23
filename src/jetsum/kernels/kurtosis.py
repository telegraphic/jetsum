"""Kernels for the spectral kurtosis (SK) along tracks (see ``jetsum.kurtosis``)."""
from __future__ import annotations

from functools import lru_cache

import cupy as cp

from .gather import C_TYPES

KURTOSIS_SRC = r'''
#ifdef HALF_IN
#include <cuda_fp16.h>
#define LOAD(v) __half2float(v)
typedef __half in_t;
#else
#define LOAD(v) ((float)(v))
typedef INPUT_T in_t;
#endif

// SK along one track per output element: track[i] placed at shift[i], in batch element batch[i],
// with its window in every slice widened by box[i] - 1 samples.
//
// One thread follows one track, so the cost does not depend on the number of masks in the bank.
extern "C" __global__
void esam_kurtosis_at(const in_t* __restrict__ x,
                      const float* __restrict__ shift_offset,    // (n_batch, n_shift) or null
                      const float* __restrict__ row_offset,      // (n_batch, n_row) or null
                      const int* __restrict__ starts, const int* __restrict__ widths,   // (n_mask, n_slice)
                      const float* __restrict__ mean_width, const int* __restrict__ rows,
                      const int* __restrict__ mask, const long long* __restrict__ shift,
                      const int* __restrict__ batch, const int* __restrict__ box,
                      float* __restrict__ out, const long long n, const int n_slice, const int n_row,
                      const long long x_batch, const long long x_row, const long long n_shift,
                      const float n_acc)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long m = (long long)mask[i] * n_slice;
    const int b = batch[i], extra = box[i] - 1;
    const float width = mean_width[mask[i]] + extra;
    // Sums are taken relative to the first value y0. For a steady tone the variance is a tiny
    // fraction of the squared mean, and would be lost to rounding in sum(y^2) - sum(y)^2 / n.
    float y0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    int nv = 0;
    for (int s = 0; s < n_slice; s++) {
        int w = widths[m + s];
        if (w == 0) continue;                              // the mask skips this slice
        w += extra;
        const long long c = shift[i] + starts[m + s];
        if (c < 0 || c + w > n_shift) continue;            // window not fully inside the data
        const in_t* __restrict__ row = x + (long long)rows[s] * x_row + b * x_batch + c;
        float y = 0.0f, o = 0.0f;
        for (int k = 0; k < w; k++) y += LOAD(row[k]);
        if (shift_offset) {
            const float* __restrict__ so = shift_offset + b * n_shift + c;
            for (int k = 0; k < w; k++) o += so[k];
            o /= w;
        }
        if (row_offset) o += row_offset[(long long)b * n_row + rows[s]];
        // Restore the background of the mean window, not of this one: windows whose widths
        // differ then have equal expected power, and only the signal can raise the SK
        y += width * o;
        if (nv == 0) y0 = y;
        const float d = y - y0;
        d1 += d;
        d2 += d * d;
        nv++;
    }
    const float fn = (float)nv, s1 = fn * y0 + d1;
    if (nv > 1 && s1 != 0.0f)
        // (N n + 1) / (n - 1) * (n S2 / S1^2 - 1), with n S2 - S1^2 = n d2 - d1^2
        out[i] = (n_acc * width * fn + 1.0f) / (fn - 1.0f) * ((fn * d2 - d1 * d1) / (s1 * s1));
    else
        out[i] = nanf("");
}

// SK of every mask at every shift from the two planes S1 (sum) and S2 (sum of squares), both
// divided by the norm of the mask. One channel per slice. Grid: x -> shift, y -> mask, z -> batch.
extern "C" __global__
void esam_kurtosis_plane(const float* __restrict__ s1_plane, float* __restrict__ sk_plane,
                         const int* __restrict__ starts, const int* __restrict__ present,
                         const int* __restrict__ lo, const int* __restrict__ hi, const int* __restrict__ count,
                         const float* __restrict__ norm,
                         const int n_mask, const int n_slice, const int W,
                         const long long s1_batch, const long long s1_row,
                         const long long sk_batch, const long long sk_row,
                         const long long t0, const long long n_shift, const float n_acc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= W) return;
    const long long t = t0 + i;
    for (int m = blockIdx.y; m < n_mask; m += gridDim.y) {
        int n = count[m];
        if (t + lo[m] < 0 || t + hi[m] > n_shift) {        // near an edge: count the samples inside
            n = 0;
            for (int s = 0; s < n_slice; s++) {
                const long long c = t + starts[(long long)m * n_slice + s];
                n += present[(long long)m * n_slice + s] && c >= 0 && c < n_shift;
            }
        }
        const float s1 = s1_plane[m * s1_row + blockIdx.z * s1_batch + i] * norm[m];
        float* __restrict__ out = sk_plane + m * sk_row + blockIdx.z * sk_batch + i;
        const float s2 = *out * norm[m], fn = (float)n;
        *out = (n > 1 && s1 != 0.0f) ? (n_acc * fn + 1.0f) / (fn - 1.0f) * (fn * (s2 / (s1 * s1)) - 1.0f) : nanf("");
    }
}
'''


@lru_cache(maxsize=None)
def module(dtype: str, device: int) -> cp.RawModule:
    """Compiled kernels for one input type."""
    option = '-DHALF_IN' if dtype == 'float16' else f'-DINPUT_T={C_TYPES[dtype]}'
    return cp.RawModule(code=KURTOSIS_SRC, options=(option,))
