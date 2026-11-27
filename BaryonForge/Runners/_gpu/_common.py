"""Shared CuPy/CUDA utilities and 1D curve interpolation primitives for GPU runners.

CuPy is imported lazily so CPU-only installs have zero extra dependencies.
"""

import numpy as np

VALID_DEVICES = ("cpu", "gpu", "cuda")

_COMMON_CUDA_SRC = r"""
#define PI 3.141592653589793238462643383279502884
#define TWO_PI 6.283185307179586476925286766559005768
#define HALF_PI 1.570796326794896619231321691639751442

__device__ __forceinline__ double eval_curve_1d(
    const double* __restrict__ nodes,
    const double* __restrict__ curve,
    int n_nodes, double inv_span, double u
) {
    double lo = nodes[0];
    double hi = nodes[n_nodes - 1];
    if (!(u >= lo && u <= hi)) return nan("");
    int i;
    if (u == hi) {
        i = n_nodes - 2;
    } else {
        i = (int)((u - lo) * inv_span);
        if (i < 0) i = 0;
        if (i > n_nodes - 2) i = n_nodes - 2;
        if (!(nodes[i] <= u && u < nodes[i + 1])) {
            int l = 0, r = n_nodes - 2;
            while (l < r) {
                int m = (l + r) >> 1;
                if (u < nodes[m]) r = m;
                else if (u >= nodes[m + 1]) l = m + 1;
                else { l = m; break; }
            }
            i = l;
        }
    }
    double t = (u - nodes[i]) / (nodes[i + 1] - nodes[i]);
    return curve[i] * (1.0 - t) + curve[i + 1] * t;
}
"""


def validate_device(device):
    """Validate runner `device` argument."""
    if device not in VALID_DEVICES:
        raise ValueError(f"Unknown device '{device}'. Expected one of {VALID_DEVICES}.")
    return device


def import_cupy():
    """Import CuPy lazily with a clear install hint when missing."""
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "device='gpu' requires CuPy (e.g. `pip install cupy-cuda12x`)."
        ) from exc
    return cp


def compile_cuda_module(src, kernel_names):
    """Compile CUDA source concatenated with shared primitives and return named kernels."""
    cp = import_cupy()
    mod = cp.RawModule(code=_COMMON_CUDA_SRC + "\n" + src)
    return {name: mod.get_function(name) for name in kernel_names}


def extract_profile_curves(model, method, M, a, other, n_threads=1):
    """Extract (nodes, curves, is_log) from a TabulatedProfile/ParamTabulatedProfile."""
    from scipy import interpolate
    from ...utils.Tabulate import _interpolate_curves

    table = getattr(model, "interp2D" if method == "projected" else "interp3D", None)
    if not (
        isinstance(table, interpolate.RegularGridInterpolator)
        and table.method == "linear"
        and not table.bounds_error
    ):
        return None

    M = np.atleast_1d(np.asarray(M, dtype=np.float64))
    a = np.broadcast_to(np.asarray(a, dtype=np.float64), M.shape)
    p_keys = getattr(model, "p_keys", [])
    k_all = [np.broadcast_to(np.asarray(other[k], dtype=np.float64), M.shape) for k in p_keys]
    pts = np.column_stack([np.log(1.0 / a), np.log(M)] + k_all)
    nodes = np.asarray(table.grid[2], dtype=np.float64)
    curves = _interpolate_curves(table, pts, axis=2, n_threads=n_threads)
    if curves is None:
        return None
    return nodes, np.ascontiguousarray(curves, dtype=np.float64), True
