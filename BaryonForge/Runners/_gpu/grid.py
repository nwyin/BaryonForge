"""Fused native-float64 CUDA kernels for 2D periodic BaryonifyGrid."""

import numpy as np
from ._common import compile_cuda_module, import_cupy

_KERNELS = None

_GRID_CUDA_SRC = r"""
extern "C" __global__ void grid_baryonify_offsets_2d(
    int n_halos, int Npix, int n_nodes, double inv_span, double res,
    const long long* __restrict__ cen,
    const double* __restrict__ off,
    const long long* __restrict__ nsize,
    const double* __restrict__ hRcut,
    const double* __restrict__ hshift,
    const double* __restrict__ nodes,
    const double* __restrict__ curves,
    double* __restrict__ pix_offsets
) {
    extern __shared__ double smem[];
    double* s_nodes = smem;
    double* s_curve = smem + n_nodes;

    int h = blockIdx.x;
    if (h >= n_halos) return;

    for (int i = threadIdx.x; i < n_nodes; i += blockDim.x) {
        s_nodes[i] = nodes[i];
        s_curve[i] = curves[(long long)h * n_nodes + i];
    }
    __syncthreads();

    long long n = nsize[h];
    long long w = n / 2;
    long long c0 = cen[2LL * h + 0], c1 = cen[2LL * h + 1];
    double o0 = off[2LL * h + 0], o1 = off[2LL * h + 1];
    double Rc = hRcut[h], sh = hshift[h];
    long long total = n * n;

    for (long long idx = threadIdx.x; idx < total; idx += blockDim.x) {
        long long a = idx / n;
        long long b = idx % n;
        long long ia = c0 - w + a; if (ia < 0) ia += Npix; if (ia >= Npix) ia -= Npix;
        long long ib = c1 - w + b; if (ib < 0) ib += Npix; if (ib >= Npix) ib -= Npix;
        double gx = (double)(a - w) * res + o0;
        double gy = (double)(b - w) * res + o1;
        double r = sqrt(gx * gx + gy * gy);
        if (!(r > 0.0) || !(r < Rc)) continue;

        double disp = eval_curve_1d(s_nodes, s_curve, n_nodes, inv_span, log(r) - sh);
        if (!isfinite(disp)) continue;
        double s = (disp / res) / r;
        // columns = [1, 0]: col 0 shifts axis 1 (y), col 1 shifts axis 0 (x)
        long long flat = ia * (long long)Npix + ib;
        atomicAdd(&pix_offsets[2LL * flat + 0], s * gy);
        atomicAdd(&pix_offsets[2LL * flat + 1], s * gx);
    }
}

__device__ __forceinline__ double cell_overlap_dev(int j, double start, double end, int N) {
    double d = fmin((double)(j + 1), end) - fmax((double)j, start);
    if (d < 0.0) d = fmin((double)(j + 1), end + (double)N) - fmax((double)j, start + (double)N);
    if (d < 0.0) d = fmin((double)(j + 1), end - (double)N) - fmax((double)j, start - (double)N);
    return d;
}

extern "C" __global__ void grid_regrid_2d(
    int N,
    const double* __restrict__ orig_map,
    const double* __restrict__ pix_offsets,
    double* __restrict__ new_map
) {
    long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * (long long)N;
    if (p >= total) return;

    double val = orig_map[p];
    if (val == 0.0) return;

    int row = (int)(p / N);
    int col = (int)(p % N);
    double x_start = fmod((double)col + pix_offsets[2LL * p + 0], (double)N);
    double y_start = fmod((double)row + pix_offsets[2LL * p + 1], (double)N);
    if (x_start < 0.0) x_start += (double)N;
    if (y_start < 0.0) y_start += (double)N;
    double x_end = x_start + 1.0, y_end = y_start + 1.0;
    int x0 = (int)x_start, y0 = (int)y_start;

    for (int di = 0; di < 2; ++di) {
        int i = (y0 + di) % N; if (i < 0) i += N;
        double dy = cell_overlap_dev(i, y_start, y_end, N);
        if (!(dy > 0.0)) continue;
        for (int dj = 0; dj < 2; ++dj) {
            int j = (x0 + dj) % N; if (j < 0) j += N;
            double dx = cell_overlap_dev(j, x_start, x_end, N);
            if (dx > 0.0 && dy > 0.0) {
                atomicAdd(&new_map[(long long)i * N + j], dx * dy * val);
            }
        }
    }
}
"""


def _get_kernels():
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = compile_cuda_module(
            _GRID_CUDA_SRC,
            ("grid_baryonify_offsets_2d", "grid_regrid_2d"),
        )
    return _KERNELS


def grid_baryonify_2d_gpu(orig_map, H, nsize, res, curves_tuple):
    """GPU fused 2D BaryonifyGrid offsets + periodic bilinear regridding."""
    cp = import_cupy()
    K = _get_kernels()

    nodes, curves, shift, R_cut = curves_tuple
    Npix = int(orig_map.shape[0])
    n_halos = int(H["M"].size)
    n_nodes = int(nodes.size)
    inv_span = float((n_nodes - 1) / (nodes[-1] - nodes[0])) if n_nodes > 1 else 0.0

    d_orig = cp.asarray(np.ascontiguousarray(orig_map, dtype=np.float64))
    d_offsets = cp.zeros((Npix * Npix, 2), dtype=cp.float64)
    d_cen = cp.asarray(np.ascontiguousarray(H["cen"], dtype=np.int64))
    d_off = cp.asarray(np.ascontiguousarray(H["off"], dtype=np.float64))
    d_nsize = cp.asarray(nsize, dtype=cp.int64)
    d_Rcut = cp.asarray(R_cut, dtype=cp.float64)
    d_shift = cp.asarray(shift, dtype=cp.float64)
    d_nodes = cp.asarray(np.ascontiguousarray(nodes, dtype=np.float64))
    d_curves = cp.asarray(np.ascontiguousarray(curves, dtype=np.float64))

    threads = 256
    K["grid_baryonify_offsets_2d"](
        (n_halos,), (threads,),
        (np.int32(n_halos), np.int32(Npix), np.int32(n_nodes), np.float64(inv_span),
         np.float64(res), d_cen, d_off, d_nsize, d_Rcut, d_shift, d_nodes, d_curves, d_offsets),
        shared_mem=2 * n_nodes * 8,
    )

    d_new = cp.zeros((Npix, Npix), dtype=cp.float64)
    K["grid_regrid_2d"](
        ((Npix * Npix + threads - 1) // threads,), (threads,),
        (np.int32(Npix), d_orig, d_offsets, d_new),
    )
    return cp.asnumpy(d_new)
