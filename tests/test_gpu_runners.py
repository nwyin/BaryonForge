"""GPU vs CPU parity tests for BaryonForge CuPy/CUDA runners."""

import warnings
import numpy as np
import healpy as hp
import pyccl as ccl
import pytest

import BaryonForge as bfg

cp = pytest.importorskip("cupy")


def _cosmology():
    return ccl.Cosmology(
        Omega_c=0.26, Omega_b=0.049, h=0.6766, sigma8=0.81, n_s=0.9665,
        matter_power_spectrum="linear",
    )


def _schneider19_params():
    return dict(
        theta_ej=4.0, theta_co=0.1, M_c=1e14, mu_beta=0.4,
        eta=0.3, eta_delta=0.3, tau=-1.5, tau_delta=0.0,
        A=0.045, M1=3e11, epsilon_h=0.015, a=0.3, n=2, epsilon=4,
        p=0.3, q=0.707, gamma=2.0, delta=7.0,
        r_steps=64, cutoff=1000, proj_cutoff=50,
    )


def test_gpu_healpix_baryonify_and_paint_match_cpu():
    cosmo = _cosmology()
    cosmo_dict = bfg.utils.build_cosmodict(cosmo)
    params = _schneider19_params()

    DMO = bfg.Profiles.Schneider19.DarkMatterOnly(**params)
    DMB = bfg.Profiles.Schneider19.DarkMatterBaryon(**params)
    bary2d = bfg.Profiles.Baryonification2D(DMO, DMB, cosmo, epsilon_max=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bary2d.setup_interpolator(
            z_min=0.1, z_max=0.6, N_samples_z=4,
            M_min=1e12, M_max=1e16, N_samples_Mass=8,
            R_min=1e-3, R_max=50, N_samples_R=64,
            verbose=False,
        )

    rng = np.random.default_rng(11)
    NSIDE = 128
    npix = hp.nside2npix(NSIDE)
    N = 120
    ra = rng.uniform(0, 360, N)
    dec = np.concatenate([rng.uniform(-89.9, 89.9, N - 4), [89.95, -89.95, 0.0, 0.0]])
    M = 10.0 ** rng.uniform(12.2, 15.2, N)
    z = rng.uniform(0.15, 0.5, N)
    cat = bfg.HaloLightConeCatalog(ra, dec, M, z, cosmo_dict.copy())
    orig = rng.poisson(10, npix).astype(np.float64)
    shell = bfg.LightconeShell(orig, cosmo=cosmo_dict.copy(), redshift=0.3)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cpu_map = bfg.BaryonifyShell(cat, shell, epsilon_max=8, model=bary2d, verbose=False, n_jobs=1, device="cpu").process()
        gpu_map = bfg.BaryonifyShell(cat, shell, epsilon_max=8, model=bary2d, verbose=False, n_jobs=1, device="gpu").process()

    assert np.isclose(gpu_map.sum(), orig.sum(), rtol=1e-12)
    np.testing.assert_allclose(gpu_map, cpu_map, rtol=1e-11, atol=1e-11)

    gas = bfg.Profiles.Schneider19.Gas(**params)
    gas_tab = bfg.utils.TabulatedProfile(gas, cosmo)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gas_tab.setup_interpolator(
            z_min=0.1, z_max=0.6, N_samples_z=4,
            M_min=1e12, M_max=1e16, N_samples_Mass=8,
            R_min=1e-3, R_max=50, N_samples_R=64,
            verbose=False,
        )
    shell0 = bfg.LightconeShell(np.zeros(npix), cosmo=cosmo_dict.copy(), redshift=0.3)
    for inc in (False, True):
        cpu_p = bfg.PaintProfilesShell(cat, shell0, epsilon_max=8, model=gas_tab, include_pixel_size=inc, verbose=False, device="cpu").process()
        gpu_p = bfg.PaintProfilesShell(cat, shell0, epsilon_max=8, model=gas_tab, include_pixel_size=inc, verbose=False, device="gpu").process()
        np.testing.assert_allclose(gpu_p, cpu_p, rtol=1e-11, atol=1e-11)


def test_gpu_grid_matches_cpu():
    cosmo = _cosmology()
    cosmo_dict = bfg.utils.build_cosmodict(cosmo)
    params = _schneider19_params()

    DMO = bfg.Profiles.Schneider19.DarkMatterOnly(**params)
    DMB = bfg.Profiles.Schneider19.DarkMatterBaryon(**params)
    bary2d = bfg.Profiles.Baryonification2D(DMO, DMB, cosmo, epsilon_max=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bary2d.setup_interpolator(
            z_min=0.1, z_max=0.6, N_samples_z=4,
            M_min=1e12, M_max=1e16, N_samples_Mass=8,
            R_min=1e-3, R_max=50, N_samples_R=64,
            verbose=False,
        )

    rng = np.random.default_rng(17)
    L, Ngrid, N_h = 100.0, 128, 80
    gmap = bfg.GriddedMap(
        map=rng.poisson(10, (Ngrid, Ngrid)).astype(np.float64),
        redshift=0.3, bins=np.linspace(0, L, Ngrid), cosmo=cosmo_dict.copy(),
    )
    hcat = bfg.HaloNDCatalog(
        x=rng.uniform(0, L, N_h), y=rng.uniform(0, L, N_h),
        M=10.0 ** rng.uniform(13.0, 15.0, N_h), redshift=0.3, cosmo=cosmo_dict.copy(),
    )
    cpu_g = bfg.BaryonifyGrid(hcat, gmap, epsilon_max=8, model=bary2d, verbose=False, device="cpu").process()
    gpu_g = bfg.BaryonifyGrid(hcat, gmap, epsilon_max=8, model=bary2d, verbose=False, device="gpu").process()
    assert np.isclose(gpu_g.sum(), gmap.map.sum(), rtol=1e-12)
    np.testing.assert_allclose(gpu_g, cpu_g, rtol=1e-11, atol=1e-11)


def test_gpu_snapshot_matches_cpu():
    cosmo = _cosmology()
    cosmo_dict = bfg.utils.build_cosmodict(cosmo)
    params = _schneider19_params()

    DMO = bfg.Profiles.Schneider19.DarkMatterOnly(**params)
    DMB = bfg.Profiles.Schneider19.DarkMatterBaryon(**params)
    bary3d = bfg.Profiles.Baryonification3D(DMO, DMB, cosmo, epsilon_max=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bary3d.setup_interpolator(
            z_min=0.1, z_max=0.6, N_samples_z=4,
            M_min=1e12, M_max=1e16, N_samples_Mass=8,
            R_min=1e-3, R_max=50, N_samples_R=64,
            verbose=False,
        )

    rng = np.random.default_rng(19)
    L, N_part, N_h = 100.0, 50_000, 80
    snap = bfg.ParticleSnapshot(
        x=rng.uniform(0, L, N_part), y=rng.uniform(0, L, N_part), z=rng.uniform(0, L, N_part),
        L=L, redshift=0.3, cosmo=cosmo_dict.copy(),
    )
    hcat = bfg.HaloNDCatalog(
        x=rng.uniform(0, L, N_h), y=rng.uniform(0, L, N_h), z=rng.uniform(0, L, N_h),
        M=10.0 ** rng.uniform(13.0, 15.0, N_h), redshift=0.3, cosmo=cosmo_dict.copy(),
    )
    cpu_s = bfg.BaryonifySnapshot(hcat, snap, epsilon_max=8, model=bary3d, verbose=False, device="cpu").process()
    gpu_s = bfg.BaryonifySnapshot(hcat, snap, epsilon_max=8, model=bary3d, verbose=False, device="gpu").process()
    for ax in ("x", "y", "z"):
        np.testing.assert_allclose(gpu_s[ax], cpu_s[ax], rtol=1e-11, atol=1e-11)
