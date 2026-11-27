"""Fused native-float64 CUDA kernels for HEALPix BaryonifyShell and PaintProfilesShell."""

import numpy as np
from ._common import compile_cuda_module, import_cupy

_KERNELS = None

_HEALPIX_CUDA_SRC = r"""
__device__ __forceinline__ void get_ring_info(
    long long nside, long long iring,
    long long &startpix, long long &ringpix, double &z, bool &shifted
) {
    long long npix = 12LL * nside * nside;
    long long ncap = 2LL * nside * (nside - 1LL);
    long long northring = (iring > 2LL * nside) ? (4LL * nside - iring) : iring;

    if (northring < nside) {
        double tmp = (double)northring * (double)northring / (3.0 * (double)nside * (double)nside);
        z = 1.0 - tmp;
        ringpix = 4LL * northring;
        shifted = true;
        startpix = 2LL * northring * (northring - 1LL);
    } else {
        z = (2.0 * (double)nside - (double)northring) / (1.5 * (double)nside);
        ringpix = 4LL * nside;
        shifted = (((northring - nside) & 1LL) == 0LL);
        startpix = ncap + (northring - nside) * 4LL * nside;
    }

    if (northring != iring) {
        z = -z;
        startpix = npix - startpix - ringpix;
    }
}

__device__ __forceinline__ long long ring_above(long long nside, double z) {
    double az = fabs(z);
    if (az <= 2.0 / 3.0) {
        return (long long)floor((double)nside * (2.0 - 1.5 * z));
    }
    long long iring = (long long)floor((double)nside * sqrt(3.0 * (1.0 - az)));
    return (z > 0.0) ? iring : (4LL * nside - iring - 1LL);
}

__device__ __forceinline__ void pix2vec_ring(
    long long nside, long long ipix, double &vx, double &vy, double &vz
) {
    long long npix = 12LL * nside * nside;
    if (ipix < 0LL || ipix >= npix) { vx = 0.0; vy = 0.0; vz = 1.0; return; }
    long long ncap = 2LL * nside * (nside - 1LL);
    double z, phi;

    if (ipix < ncap) {
        long long iphi = ipix + 1LL;
        long long iring = (long long)(0.5 * (1.0 + sqrt((double)(2LL * iphi - 1LL))));
        if (iring < 1LL) iring = 1LL;
        while (iring > 1LL && 2LL * iring * (iring - 1LL) >= iphi) --iring;
        while (2LL * iring * (iring + 1LL) <  iphi) ++iring;
        long long ip = iphi - 2LL * iring * (iring - 1LL);
        z = 1.0 - (double)(iring * iring) / (3.0 * (double)nside * (double)nside);
        phi = ((double)ip - 0.5) * (HALF_PI / (double)iring);
    } else if (ipix < npix - ncap) {
        long long ip = ipix - ncap;
        long long nl4 = 4LL * nside;
        long long iring = ip / nl4 + nside;
        long long iphi = (ip % nl4) + 1LL;
        double fodd = ((iring + nside) & 1LL) ? 1.0 : 0.5;
        z = (2.0 * (double)nside - (double)iring) / (1.5 * (double)nside);
        phi = ((double)iphi - fodd) * (HALF_PI / (double)nside);
    } else {
        long long iphi = npix - ipix;
        long long iring = (long long)(0.5 * (1.0 + sqrt((double)(2LL * iphi - 1LL))));
        if (iring < 1LL) iring = 1LL;
        while (iring > 1LL && 2LL * iring * (iring - 1LL) >= iphi) --iring;
        while (2LL * iring * (iring + 1LL) <  iphi) ++iring;
        long long ip = 4LL * iring + 1LL - (iphi - 2LL * iring * (iring - 1LL));
        z = -1.0 + (double)(iring * iring) / (3.0 * (double)nside * (double)nside);
        phi = ((double)ip - 0.5) * (HALF_PI / (double)iring);
    }

    double sth = sqrt(fmax(0.0, (1.0 - z) * (1.0 + z)));
    vx = sth * cos(phi);
    vy = sth * sin(phi);
    vz = z;
}

__device__ __forceinline__ void get_interp_weights_ring(
    long long nside, double theta, double phi,
    long long pix[4], double wgt[4]
) {
    double z = cos(theta);
    double p = fmod(phi, TWO_PI);
    if (p < 0.0) p += TWO_PI;

    long long ir1 = ring_above(nside, z);
    long long ir2 = ir1 + 1LL;
    double theta1 = 0.0, theta2 = PI;

    if (ir1 > 0LL) {
        long long sp, nr;
        double z1;
        bool shifted;
        get_ring_info(nside, ir1, sp, nr, z1, shifted);
        double dphi = TWO_PI / (double)nr;
        double shift = shifted ? 0.5 : 0.0;
        double tmp = p / dphi - shift;
        long long i1 = (long long)floor(tmp);
        double w1 = tmp - (double)i1;
        long long i2 = i1 + 1LL;
        if (i1 < 0LL) i1 += nr;
        if (i2 >= nr) i2 -= nr;
        pix[0] = sp + i1;
        pix[1] = sp + i2;
        wgt[0] = 1.0 - w1;
        wgt[1] = w1;
        theta1 = acos(fmax(-1.0, fmin(1.0, z1)));
    }
    if (ir2 < 4LL * nside) {
        long long sp, nr;
        double z2;
        bool shifted;
        get_ring_info(nside, ir2, sp, nr, z2, shifted);
        double dphi = TWO_PI / (double)nr;
        double shift = shifted ? 0.5 : 0.0;
        double tmp = p / dphi - shift;
        long long i1 = (long long)floor(tmp);
        double w1 = tmp - (double)i1;
        long long i2 = i1 + 1LL;
        if (i1 < 0LL) i1 += nr;
        if (i2 >= nr) i2 -= nr;
        pix[2] = sp + i1;
        pix[3] = sp + i2;
        wgt[2] = 1.0 - w1;
        wgt[3] = w1;
        theta2 = acos(fmax(-1.0, fmin(1.0, z2)));
    }

    if (ir1 == 0LL) {
        double wtheta = theta / theta2;
        wgt[2] *= wtheta;
        wgt[3] *= wtheta;
        double fac = (1.0 - wtheta) * 0.25;
        wgt[0] = fac; wgt[1] = fac; wgt[2] += fac; wgt[3] += fac;
        pix[0] = (pix[2] + 2LL) & 3LL;
        pix[1] = (pix[3] + 2LL) & 3LL;
    } else if (ir2 == 4LL * nside) {
        double wtheta = (theta - theta1) / (PI - theta1);
        wgt[0] *= (1.0 - wtheta);
        wgt[1] *= (1.0 - wtheta);
        double fac = wtheta * 0.25;
        wgt[0] += fac; wgt[1] += fac; wgt[2] = fac; wgt[3] = fac;
        long long npix = 12LL * nside * nside;
        pix[2] = ((pix[0] + 2LL) & 3LL) + npix - 4LL;
        pix[3] = ((pix[1] + 2LL) & 3LL) + npix - 4LL;
    } else {
        double wtheta = (theta - theta1) / (theta2 - theta1);
        wgt[0] *= (1.0 - wtheta);
        wgt[1] *= (1.0 - wtheta);
        wgt[2] *= wtheta;
        wgt[3] *= wtheta;
    }
}

__device__ __forceinline__ void apply_baryonify_vec(
    long long p, double vx, double vy, double vz,
    double hx, double hy, double hz, double Dh, double ah,
    double R_cut_h, double shift_h,
    const double* __restrict__ s_nodes,
    const double* __restrict__ s_curve,
    int n_nodes, double inv_span,
    double* __restrict__ pix_offsets
) {
    double px = vx * Dh, py = vy * Dh, pz = vz * Dh;
    double dx = px - hx * Dh, dy = py - hy * Dh, dz = pz - hz * Dh;
    double r_sep = sqrt((dx * dx + dy * dy) + dz * dz);
    if (!(r_sep > 0.0)) return;
    double r_comov = r_sep / ah;
    if (!(r_comov < R_cut_h)) return;

    double disp_c = eval_curve_1d(s_nodes, s_curve, n_nodes, inv_span, log(r_comov) - shift_h);
    if (!isfinite(disp_c)) return;
    double disp = disp_c * ah;

    double ox = disp * (dx / r_sep);
    double oy = disp * (dy / r_sep);
    double oz = disp * (dz / r_sep);
    if (!isfinite(ox)) ox = 0.0;
    if (!isfinite(oy)) oy = 0.0;
    if (!isfinite(oz)) oz = 0.0;

    double nx = px + ox, ny = py + oy, nz = pz + oz;
    double norm = sqrt((nx * nx + ny * ny) + nz * nz);
    long long base = 3LL * p;
    atomicAdd(&pix_offsets[base + 0], nx / norm - vx);
    atomicAdd(&pix_offsets[base + 1], ny / norm - vy);
    atomicAdd(&pix_offsets[base + 2], nz / norm - vz);
}

__device__ __forceinline__ void apply_baryonify_pixel(
    long long nside, long long p,
    double hx, double hy, double hz, double Dh, double ah,
    double R_cut_h, double shift_h,
    const double* __restrict__ s_nodes,
    const double* __restrict__ s_curve,
    int n_nodes, double inv_span,
    double* __restrict__ pix_offsets
) {
    double vx, vy, vz;
    pix2vec_ring(nside, p, vx, vy, vz);
    apply_baryonify_vec(p, vx, vy, vz, hx, hy, hz, Dh, ah, R_cut_h, shift_h,
                        s_nodes, s_curve, n_nodes, inv_span, pix_offsets);
}

extern "C" __global__ void healpix_baryonify_offsets(
    long long nside, int n_halos, int n_nodes, double inv_span,
    const double* __restrict__ hvec,
    const double* __restrict__ hD,
    const double* __restrict__ ha,
    const double* __restrict__ hrad,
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

    double hx = hvec[3LL * h + 0], hy = hvec[3LL * h + 1], hz = hvec[3LL * h + 2];
    double Dh = hD[h], ah = ha[h], rad = hrad[h], R_cut_h = hRcut[h], shift_h = hshift[h];

    double theta_h = acos(fmax(-1.0, fmin(1.0, hz)));
    double phi_h = atan2(hy, hx);
    if (phi_h < 0.0) phi_h += TWO_PI;

    double cos_r = cos(fmin(rad, PI));
    double sin_th = sin(theta_h);

    long long r_min = ring_above(nside, cos(fmax(0.0, theta_h - rad)));
    long long r_max = ring_above(nside, cos(fmin(PI,  theta_h + rad))) + 2LL;
    if (r_min < 1LL) r_min = 1LL;
    if (r_max > 4LL * nside - 1LL) r_max = 4LL * nside - 1LL;

    // Small-halo path: exact min_pixels = 4 fallback matching HealpixRunner._chunk_pixels
    double pix_rad = sqrt(PI / (3.0 * (double)nside * (double)nside));
    if (rad < 3.0 * pix_rad) {
        if (threadIdx.x == 0) {
            long long found[32];
            int cnt = 0;
            for (long long ir = r_min; ir <= r_max; ++ir) {
                long long sp, nr;
                double zr;
                bool shifted;
                get_ring_info(nside, ir, sp, nr, zr, shifted);
                double sin_r = sqrt(fmax(0.0, (1.0 - zr) * (1.0 + zr)));
                double dphi_ring = TWO_PI / (double)nr;
                double shift = shifted ? 0.5 : 0.0;
                double denom = sin_th * sin_r;
                double c_dphi = (denom > 1e-15) ? ((cos_r - hz * zr) / denom) : -2.0;
                long long j_lo, j_hi;
                if (c_dphi <= -1.0) { j_lo = 0; j_hi = nr - 1; }
                else if (c_dphi >= 1.0) { continue; }
                else {
                    double dphi = acos(c_dphi) + 1.5 * dphi_ring;
                    j_lo = (long long)floor((phi_h - dphi) / dphi_ring - shift);
                    j_hi = (long long)ceil((phi_h + dphi) / dphi_ring - shift);
                    if (j_hi - j_lo + 1LL >= nr) { j_lo = 0; j_hi = nr - 1; }
                }
                for (long long j = j_lo; j <= j_hi; ++j) {
                    long long jj = j % nr; if (jj < 0) jj += nr;
                    long long p = sp + jj;
                    double vx, vy, vz;
                    pix2vec_ring(nside, p, vx, vy, vz);
                    if (vx * hx + vy * hy + vz * hz >= cos_r) {
                        if (cnt < 32) found[cnt] = p;
                        cnt++;
                    }
                }
            }
            if (cnt < 4) {
                long long ipix[4];
                double wgt[4];
                get_interp_weights_ring(nside, theta_h, phi_h, ipix, wgt);
                for (int k = 0; k < 4; ++k) {
                    apply_baryonify_pixel(nside, ipix[k], hx, hy, hz, Dh, ah, R_cut_h, shift_h,
                                          s_nodes, s_curve, n_nodes, inv_span, pix_offsets);
                }
            } else {
                for (int k = 0; k < cnt && k < 32; ++k) {
                    apply_baryonify_pixel(nside, found[k], hx, hy, hz, Dh, ah, R_cut_h, shift_h,
                                          s_nodes, s_curve, n_nodes, inv_span, pix_offsets);
                }
            }
        }
        return;
    }

    for (long long ir = r_min; ir <= r_max; ++ir) {
        long long sp, nr;
        double zr;
        bool shifted;
        get_ring_info(nside, ir, sp, nr, zr, shifted);
        double sin_r = sqrt(fmax(0.0, (1.0 - zr) * (1.0 + zr)));
        double dphi_ring = TWO_PI / (double)nr;
        double shift = shifted ? 0.5 : 0.0;
        double denom = sin_th * sin_r;
        double c_dphi = (denom > 1e-15) ? ((cos_r - hz * zr) / denom) : -2.0;

        long long j_lo, j_hi;
        if (c_dphi <= -1.0) { j_lo = 0; j_hi = nr - 1; }
        else if (c_dphi >= 1.0) { continue; }
        else {
            double dphi = acos(c_dphi) + 1.5 * dphi_ring;
            j_lo = (long long)floor((phi_h - dphi) / dphi_ring - shift);
            j_hi = (long long)ceil((phi_h + dphi) / dphi_ring - shift);
            if (j_hi - j_lo + 1LL >= nr) { j_lo = 0; j_hi = nr - 1; }
        }

        long long span = j_hi - j_lo + 1LL;
        for (long long idx = threadIdx.x; idx < span; idx += blockDim.x) {
            long long j = (j_lo + idx) % nr;
            if (j < 0) j += nr;
            double phi = ((double)j + shift) * dphi_ring;
            double sphi, cphi;
            sincos(phi, &sphi, &cphi);
            double vx = sin_r * cphi, vy = sin_r * sphi, vz = zr;
            if (vx * hx + vy * hy + vz * hz >= cos_r) {
                apply_baryonify_vec(sp + j, vx, vy, vz, hx, hy, hz, Dh, ah, R_cut_h, shift_h,
                                    s_nodes, s_curve, n_nodes, inv_span, pix_offsets);
            }
        }
    }
}

extern "C" __global__ void healpix_regrid(
    long long nside, long long npix,
    const double* __restrict__ orig_map,
    const double* __restrict__ pix_offsets,
    double* __restrict__ new_map
) {
    long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npix) return;

    double val = orig_map[p];
    if (val == 0.0) return;

    long long base = 3LL * p;
    double ox = pix_offsets[base + 0], oy = pix_offsets[base + 1], oz = pix_offsets[base + 2];
    if (ox == 0.0 && oy == 0.0 && oz == 0.0) {
        atomicAdd(&new_map[p], val);
        return;
    }

    double vx, vy, vz;
    pix2vec_ring(nside, p, vx, vy, vz);
    double nx = vx + ox, ny = vy + oy, nz = vz + oz;
    double norm = sqrt((nx * nx + ny * ny) + nz * nz);
    if (!(norm > 0.0) || !isfinite(norm)) {
        atomicAdd(&new_map[p], val);
        return;
    }
    double theta = acos(fmax(-1.0, fmin(1.0, nz / norm)));
    double phi = atan2(ny, nx);
    if (phi < 0.0) phi += TWO_PI;

    long long c_pix[4];
    double c_wgt[4];
    get_interp_weights_ring(nside, theta, phi, c_pix, c_wgt);
    for (int k = 0; k < 4; ++k) {
        atomicAdd(&new_map[c_pix[k]], c_wgt[k] * val);
    }
}

extern "C" __global__ void healpix_paint_profiles(
    long long nside, int n_halos, int n_nodes, double inv_span,
    int is_log, int include_pixel_size, double pixarea,
    const double* __restrict__ hvec,
    const double* __restrict__ hD,
    const double* __restrict__ ha,
    const double* __restrict__ hrad,
    const double* __restrict__ nodes,
    const double* __restrict__ curves,
    double* __restrict__ new_map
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

    double hx = hvec[3LL * h + 0], hy = hvec[3LL * h + 1], hz = hvec[3LL * h + 2];
    double Dh = hD[h], ah = ha[h], rad = hrad[h];
    double area = include_pixel_size ? (pixarea * Dh * Dh) : 1.0;

    double theta_h = acos(fmax(-1.0, fmin(1.0, hz)));
    double phi_h = atan2(hy, hx);
    if (phi_h < 0.0) phi_h += TWO_PI;

    double cos_r = cos(fmin(rad, PI));
    double sin_th = sin(theta_h);

    long long r_min = ring_above(nside, cos(fmax(0.0, theta_h - rad)));
    long long r_max = ring_above(nside, cos(fmin(PI,  theta_h + rad))) + 2LL;
    if (r_min < 1LL) r_min = 1LL;
    if (r_max > 4LL * nside - 1LL) r_max = 4LL * nside - 1LL;

    for (long long ir = r_min; ir <= r_max; ++ir) {
        long long sp, nr;
        double zr;
        bool shifted;
        get_ring_info(nside, ir, sp, nr, zr, shifted);
        double sin_r = sqrt(fmax(0.0, (1.0 - zr) * (1.0 + zr)));
        double dphi_ring = TWO_PI / (double)nr;
        double shift = shifted ? 0.5 : 0.0;
        double denom = sin_th * sin_r;
        double c_dphi = (denom > 1e-15) ? ((cos_r - hz * zr) / denom) : -2.0;

        long long j_lo, j_hi;
        if (c_dphi <= -1.0) { j_lo = 0; j_hi = nr - 1; }
        else if (c_dphi >= 1.0) { continue; }
        else {
            double dphi = acos(c_dphi) + 1.5 * dphi_ring;
            j_lo = (long long)floor((phi_h - dphi) / dphi_ring - shift);
            j_hi = (long long)ceil((phi_h + dphi) / dphi_ring - shift);
            if (j_hi - j_lo + 1LL >= nr) { j_lo = 0; j_hi = nr - 1; }
        }

        long long span = j_hi - j_lo + 1LL;
        for (long long idx = threadIdx.x; idx < span; idx += blockDim.x) {
            long long j = (j_lo + idx) % nr;
            if (j < 0) j += nr;
            double phi = ((double)j + shift) * dphi_ring;
            double sphi, cphi;
            sincos(phi, &sphi, &cphi);
            double vx = sin_r * cphi, vy = sin_r * sphi, vz = zr;
            if (vx * hx + vy * hy + vz * hz >= cos_r) {
                double dx = (vx - hx) * Dh, dy = (vy - hy) * Dh, dz = (vz - hz) * Dh;
                double r_comov = sqrt((dx * dx + dy * dy) + dz * dz) / ah;
                double val = eval_curve_1d(s_nodes, s_curve, n_nodes, inv_span, log(r_comov));
                if (is_log) val = exp(val);
                if (isfinite(val)) {
                    atomicAdd(&new_map[sp + j], val * area);
                }
            }
        }
    }
}
"""


def _get_kernels():
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = compile_cuda_module(
            _HEALPIX_CUDA_SRC,
            ("healpix_baryonify_offsets", "healpix_regrid", "healpix_paint_profiles"),
        )
    return _KERNELS


def healpix_baryonify_gpu(orig_map, NSIDE, H, curves_tuple):
    """GPU fused BaryonifyShell using CuPy/CUDA RawKernels."""
    cp = import_cupy()
    K = _get_kernels()

    nodes, curves, shift, R_cut = curves_tuple
    n_halos = int(H["M"].size)
    n_nodes = int(nodes.size)
    inv_span = float((n_nodes - 1) / (nodes[-1] - nodes[0])) if n_nodes > 1 else 0.0
    npix = int(orig_map.size)

    d_orig = cp.asarray(orig_map, dtype=cp.float64)
    d_offsets = cp.zeros((npix, 3), dtype=cp.float64)
    d_hvec = cp.asarray(np.ascontiguousarray(H["vec"], dtype=cp.float64))
    d_hD = cp.asarray(H["D"], dtype=cp.float64)
    d_ha = cp.asarray(H["a"], dtype=cp.float64)
    d_hrad = cp.asarray(H["radius"], dtype=cp.float64)
    d_hRcut = cp.asarray(R_cut, dtype=cp.float64)
    d_hshift = cp.asarray(shift, dtype=cp.float64)
    d_nodes = cp.asarray(np.ascontiguousarray(nodes, dtype=cp.float64))
    d_curves = cp.asarray(np.ascontiguousarray(curves, dtype=cp.float64))

    threads = 256
    K["healpix_baryonify_offsets"](
        (n_halos,), (threads,),
        (np.int64(NSIDE), np.int32(n_halos), np.int32(n_nodes), np.float64(inv_span),
         d_hvec, d_hD, d_ha, d_hrad, d_hRcut, d_hshift, d_nodes, d_curves, d_offsets),
        shared_mem=2 * n_nodes * 8,
    )

    d_new = cp.zeros(npix, dtype=cp.float64)
    K["healpix_regrid"](
        ((npix + threads - 1) // threads,), (threads,),
        (np.int64(NSIDE), np.int64(npix), d_orig, d_offsets, d_new),
    )
    return cp.asnumpy(d_new)


def healpix_paint_gpu(npix, NSIDE, H, curves_tuple, include_pixel_size, pixarea):
    """GPU fused PaintProfilesShell using CuPy/CUDA RawKernels."""
    cp = import_cupy()
    K = _get_kernels()

    nodes, curves, is_log = curves_tuple
    n_halos = int(H["M"].size)
    n_nodes = int(nodes.size)
    inv_span = float((n_nodes - 1) / (nodes[-1] - nodes[0])) if n_nodes > 1 else 0.0

    d_new = cp.zeros(int(npix), dtype=cp.float64)
    d_hvec = cp.asarray(np.ascontiguousarray(H["vec"], dtype=cp.float64))
    d_hD = cp.asarray(H["D"], dtype=cp.float64)
    d_ha = cp.asarray(H["a"], dtype=cp.float64)
    d_hrad = cp.asarray(H["radius"], dtype=cp.float64)
    d_nodes = cp.asarray(np.ascontiguousarray(nodes, dtype=cp.float64))
    d_curves = cp.asarray(np.ascontiguousarray(curves, dtype=cp.float64))

    threads = 256
    K["healpix_paint_profiles"](
        (n_halos,), (threads,),
        (np.int64(NSIDE), np.int32(n_halos), np.int32(n_nodes), np.float64(inv_span),
         np.int32(1 if is_log else 0), np.int32(1 if include_pixel_size else 0),
         np.float64(pixarea), d_hvec, d_hD, d_ha, d_hrad, d_nodes, d_curves, d_new),
        shared_mem=2 * n_nodes * 8,
    )
    return cp.asnumpy(d_new)
