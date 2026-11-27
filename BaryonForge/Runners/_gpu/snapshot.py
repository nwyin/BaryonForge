"""Fused native-float64 CUDA kernel for 3D/2D particle BaryonifySnapshot."""

import numpy as np
from ._common import compile_cuda_module, import_cupy

_KERNELS = None

_SNAPSHOT_CUDA_SRC = r"""
__device__ __forceinline__ double periodic_diff(double dx, double L) {
    if (dx >  0.5 * L) dx -= L;
    if (dx < -0.5 * L) dx += L;
    return dx;
}

__device__ __forceinline__ void cell_range_dev(double center, double R, double L, int n, int &lo, int &hi) {
    lo = (int)floor((center - R) / L * (double)n - 1e-9);
    hi = (int)floor((center + R) / L * (double)n + 1e-9);
    if (hi - lo + 1 > n) { lo = 0; hi = n - 1; }
}

extern "C" __global__ void snapshot_baryonify_offsets(
    int n_halos, int n_nodes, double inv_span, double L,
    int nx, int ny, int nz,
    const double* __restrict__ xs,
    const double* __restrict__ ys,
    const double* __restrict__ zs,
    const long long* __restrict__ order,
    const long long* __restrict__ starts,
    const double* __restrict__ centers,
    const double* __restrict__ R_q,
    const double* __restrict__ R_cut,
    const double* __restrict__ shift,
    const double* __restrict__ nodes,
    const double* __restrict__ curves,
    double* __restrict__ out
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

    double cx = centers[3LL * h + 0], cy = centers[3LL * h + 1], cz = centers[3LL * h + 2];
    double R = R_q[h], Rc = R_cut[h], sh = shift[h];

    int x_lo, x_hi, y_lo, y_hi, z_lo, z_hi;
    cell_range_dev(cx, R, L, nx, x_lo, x_hi);
    cell_range_dev(cy, R, L, ny, y_lo, y_hi);
    cell_range_dev(cz, R, L, nz, z_lo, z_hi);

    int sx = x_hi - x_lo + 1, sy = y_hi - y_lo + 1, sz = z_hi - z_lo + 1;
    long long n_cells = (long long)sx * (long long)sy * (long long)sz;

    for (long long ci = threadIdx.x; ci < n_cells; ci += blockDim.x) {
        int iz_off = (int)(ci % sz);
        long long tmp = ci / sz;
        int iy_off = (int)(tmp % sy);
        int ix_off = (int)(tmp / sy);

        int ix = (x_lo + ix_off) % nx; if (ix < 0) ix += nx;
        int iy = (y_lo + iy_off) % ny; if (iy < 0) iy += ny;
        int iz = (z_lo + iz_off) % nz; if (iz < 0) iz += nz;

        long long c = ((long long)ix * ny + iy) * nz + iz;
        for (long long p = starts[c]; p < starts[c + 1]; ++p) {
            double dx = periodic_diff(xs[p] - cx, L);
            double dy = periodic_diff(ys[p] - cy, L);
            double dz = periodic_diff(zs[p] - cz, L);
            double d = sqrt((dx * dx + dy * dy) + dz * dz);
            if (!(d <= R) || !(d < Rc) || !(d > 0.0)) continue;

            double disp = eval_curve_1d(s_nodes, s_curve, n_nodes, inv_span, log(d) - sh);
            if (!isfinite(disp)) continue;

            long long o = order[p];
            atomicAdd(&out[3LL * o + 0], disp * (dx / d));
            atomicAdd(&out[3LL * o + 1], disp * (dy / d));
            atomicAdd(&out[3LL * o + 2], disp * (dz / d));
        }
    }
}
"""


def _get_kernels():
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = compile_cuda_module(_SNAPSHOT_CUDA_SRC, ("snapshot_baryonify_offsets",))
    return _KERNELS


def snapshot_baryonify_gpu(index, pos, R_q, curves_tuple, L, gpu_cache=None):
    """GPU fused BaryonifySnapshot offsets over cell-sorted particle index."""
    cp = import_cupy()
    K = _get_kernels()

    nodes, curves, shift, R_cut = curves_tuple
    n_halos = int(R_q.size)
    n_nodes = int(nodes.size)
    inv_span = float((n_nodes - 1) / (nodes[-1] - nodes[0])) if n_nodes > 1 else 0.0
    n_part = int(index["order"].size)
    nx, ny, nz = (int(index["n"][0]), int(index["n"][1]), int(index["n"][2]))

    if gpu_cache is not None and "xs" in gpu_cache:
        d_xs, d_ys, d_zs = gpu_cache["xs"], gpu_cache["ys"], gpu_cache["zs"]
        d_order, d_starts = gpu_cache["order"], gpu_cache["starts"]
    else:
        d_xs = cp.asarray(index["xs"], dtype=cp.float64)
        d_ys = cp.asarray(index["ys"], dtype=cp.float64)
        d_zs = cp.asarray(index["zs"], dtype=cp.float64)
        d_order = cp.asarray(index["order"], dtype=cp.int64)
        d_starts = cp.asarray(index["starts"], dtype=cp.int64)
        if gpu_cache is not None:
            gpu_cache.update(xs=d_xs, ys=d_ys, zs=d_zs, order=d_order, starts=d_starts)

    d_out = cp.zeros((n_part, 3), dtype=cp.float64)
    d_centers = cp.asarray(np.ascontiguousarray(pos, dtype=cp.float64))
    d_Rq = cp.asarray(R_q, dtype=cp.float64)
    d_Rcut = cp.asarray(R_cut, dtype=cp.float64)
    d_shift = cp.asarray(shift, dtype=cp.float64)
    d_nodes = cp.asarray(np.ascontiguousarray(nodes, dtype=cp.float64))
    d_curves = cp.asarray(np.ascontiguousarray(curves, dtype=cp.float64))

    threads = 256
    K["snapshot_baryonify_offsets"](
        (n_halos,), (threads,),
        (np.int32(n_halos), np.int32(n_nodes), np.float64(inv_span), np.float64(L),
         np.int32(nx), np.int32(ny), np.int32(nz),
         d_xs, d_ys, d_zs, d_order, d_starts,
         d_centers, d_Rq, d_Rcut, d_shift, d_nodes, d_curves, d_out),
        shared_mem=2 * n_nodes * 8,
    )
    return cp.asnumpy(d_out)
