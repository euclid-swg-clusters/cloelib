import numpy as np
from numpy.testing import assert_allclose, assert_raises

from cloelib.auxiliary.cluster_covariance import get_gt_covariance
from cloelib.cosmology.camb_cosmology import CAMBBackground, CAMBLinearPerturbations
from cloelib.observables.halos.halo_abundance import CastroHaloAbundance
from cloelib.observables.halos.halo_mass_observable import (
    LognormalPowerLawHaloMassObservable,
)
from cloelib.observables.halos.halo_model_properties import HaloModelProperties
from cloelib.observables.halos.halo_profile import (
    BMOHaloProfile,
    EmulatorMiscenteredHaloProfile,
    MiscenteredHaloProfile,
)
from cloelib.observables.halos.selection_function import GaussianSelectionFunction
from cloelib.summary_statistics.clusters import (
    ClusterStatisticsModeling,
    ClusterWeakLensing,
)

# Source redshift distribution: skew-normal parameters and lower edges of the
# tomographic bins, placeholder values provided by OU-SHE
_NZ_KWARGS = dict(
    mean_nz=np.array(
        [0.18739829, 0.33775482, 0.50338379, 0.66827123, 0.86322198, 1.30780699]
    ),
    sigma_nz=np.array(
        [0.85102341, 0.77623404, 0.74479123, 0.79814509, 0.85482975, 0.77782535]
    ),
    alpha_nz=np.array(
        [7.4511585, 3.12760121, 3.24293517, 6.36498593, 4.32074969, 1.50975262]
    ),
    z_min_tomo_bin=np.array([0.2398, 0.3117, 0.4304, 0.6960, 0.8876, 1.1267]),
)


def _get_cluster_weak_lensing():
    _H0 = 67.7
    _h = _H0 / 100.0
    background = CAMBBackground(
        H0=_H0,
        Omega_cdm0=0.12 / _h**2,
        Omega_b0=0.022 / _h**2,
        Omega_k0=0.0,
        w0=-1.0,
        wa=0.0,
        ns=0.96,
        mnu=0.06,
        As=2e-9,
        gamma_MG=0.0,
        N_mnu=1,
    )
    perturbations = CAMBLinearPerturbations(background, np.linspace(0.0, 2.0, 100))
    halo_model_properties = HaloModelProperties(
        perturbations, z=np.linspace(0.01, 2.0, 100), k=np.geomspace(1e-4, 10.0, 500)
    )
    selection_function = GaussianSelectionFunction(
        halo_mass_observable=LognormalPowerLawHaloMassObservable(
            A_l=52.0, B_l=0.9, C_l=0.5, sig_A_l=0.2, sig_B_l=-0.05, sig_C_l=0.001
        ),
        sig_lambda_norm=0.9,
        sig_lambda_z=0.1,
        sig_lambda_exponent=0.4,
        sig_z_z=0.025,
        sig_z_lambda=5.0e-6,
        lambda_tab_integ=[31, 31],
        z_tab_integ=31,
    )
    cluster_statistics_modeling = ClusterStatisticsModeling(
        CastroHaloAbundance(halo_model_properties),
        selection_function,
        integ_k_arr=np.geomspace(1.1e-4, 9.9, 400),
        integ_mass_arr=np.logspace(13.5, 15.5, 41),
        integ_lambda_true_arr=np.geomspace(5.0, 250.0, 51),
        integ_ztrue_arr=np.linspace(0.2, 0.9, 15),
        area=10313.0,
    )
    profile = BMOHaloProfile(halo_model_properties, two_halo="sum", trunc_fact=3.0)
    profile.set_source_redshift_distribution(**_NZ_KWARGS, zs_max=2.0)
    miscentered_profile = EmulatorMiscenteredHaloProfile(
        halo_model_properties, two_halo="sum"
    )
    miscentered_profile.set_weights()
    return ClusterWeakLensing(
        cluster_statistics_modeling,
        profile,
        halo_concentration=4.0,
        miscentered_profile=miscentered_profile,
    )


def test_lensing_miscentering():
    # Centered and miscentered populations of clusters
    print("# Lensing profile with miscentering")

    cluster_wl = _get_cluster_weak_lensing()
    z_obs_edges = np.array([0.3, 0.5, 0.7])
    lambda_obs_edges = np.array([20.0, 30.0, 60.0])
    radius_edges = np.geomspace(0.3, 10.0, 6)
    args = (z_obs_edges, lambda_obs_edges, radius_edges)
    sigma_off = 0.3  # Mpc/h

    print("    centered and miscentered fractions")
    DS_cen = cluster_wl.get_DeltaSigma(*args)
    DS_off = cluster_wl.get_DeltaSigma(*args, miscentering_params=(0.0, sigma_off))
    DS_mix = cluster_wl.get_DeltaSigma(*args, miscentering_params=(0.7, sigma_off))
    assert DS_mix.shape == (2, 2, 5)
    assert_allclose(
        cluster_wl.get_DeltaSigma(*args, miscentering_params=(1.0, sigma_off)),
        DS_cen,
        rtol=1e-12,
    )
    assert_allclose(DS_mix, 0.7 * DS_cen + 0.3 * DS_off, rtol=1e-10)
    # the miscentering lowers DeltaSigma at small radii
    assert np.all(DS_off[..., 0] < DS_cen[..., 0])

    print("    mixture of miscentered populations")
    assert_allclose(
        cluster_wl.get_DeltaSigma(
            *args, miscentering_params=((0.7, None), (0.3, sigma_off))
        ),
        DS_mix,
        rtol=1e-12,
    )
    DS_off_narrow = cluster_wl.get_DeltaSigma(*args, miscentering_params=(0.0, 0.1))
    assert_allclose(
        cluster_wl.get_DeltaSigma(
            *args, miscentering_params=((0.4, 0.1), (0.6, sigma_off))
        ),
        0.4 * DS_off_narrow + 0.6 * DS_off,
        rtol=1e-10,
    )

    print("    reduced shear profile")
    gt_cen = cluster_wl.get_gt(*args)
    gt_off = cluster_wl.get_gt(*args, miscentering_params=(0.0, sigma_off))
    assert_allclose(
        cluster_wl.get_gt(*args, miscentering_params=(0.7, sigma_off)),
        0.7 * gt_cen + 0.3 * gt_off,
        rtol=1e-10,
    )

    print("    reduced shear")
    gt_lin = cluster_wl.get_gt(
        *args, miscentering_params=(0.7, sigma_off), reduced_shear=False
    )
    ratio = (0.7 * gt_cen + 0.3 * gt_off) / gt_lin
    # g_t = gamma_t / (1 - kappa) > gamma_t, with kappa decreasing with radius
    assert np.all(ratio > 1.0) and np.all(ratio < 1.5)
    assert np.all(np.diff(ratio, axis=-1) < 0.0)
    # with <Sigma_crit^-2> = 0 the reduced shear is the tangential shear
    csm = cluster_wl.cluster_statitstics_modeling
    ztrue = csm.tabulated_integrands["ztrue"]
    sig_crit_inv = np.tile(cluster_wl.profile.sigma_crit_inv_eff(ztrue), (2, 1))
    assert_allclose(
        cluster_wl._get_profile(
            *args,
            sig_crit_inv,
            miscentering_params=(0.7, sigma_off),
            effective_inverse_critical_surface_mass_density_2=np.zeros_like(
                sig_crit_inv
            ),
        ),
        gt_lin,
        rtol=1e-10,
    )
    # the reduced shear requires <Sigma_crit^-1> too
    with assert_raises(ValueError):
        cluster_wl._get_profile(
            *args,
            effective_inverse_critical_surface_mass_density_2=np.zeros_like(
                sig_crit_inv
            ),
        )
    # reduced shear of each halo, integrated over the selection function
    profile_args = (
        0.5 * (radius_edges[:-1] + radius_edges[1:]),
        ztrue,
        csm.tabulated_integrands["M"],
        4.0,
    )
    halo_bias = csm.tabulated_integrands["bias(ztrue,M)"]
    s1 = cluster_wl.profile.sigma_crit_inv_eff(ztrue)[:, np.newaxis, np.newaxis]
    s2 = cluster_wl.profile.sigma_crit_inv_eff(ztrue, power=2)[
        :, np.newaxis, np.newaxis
    ]
    g_halo = (
        s1
        * cluster_wl.profile.excess_surface_mass_density(
            *profile_args, halo_bias=halo_bias
        )
        / (
            1.0
            - np.divide(s2, s1, out=np.zeros_like(s1), where=s1 > 0.0)
            * cluster_wl.profile.surface_mass_density(*profile_args, halo_bias=halo_bias)
        )
    )
    window = csm.window_redshift_richness_observed(z_obs_edges, lambda_obs_edges)
    counts = csm.integrate_probe_function_in_redshift(
        csm.integrate_probe_function_in_mass(np.ones((1, 1)), window)
    )
    assert_allclose(
        gt_cen,
        csm.integrate_probe_function_in_redshift(
            csm.integrate_probe_function_in_mass(g_halo, window[..., np.newaxis])
        )
        / counts[..., np.newaxis],
        rtol=1e-10,
    )

    print("    covariance")
    # the miscentering parameters are passed to the covariance
    _, cov_misc = cluster_wl.get_gt(
        *args, miscentering_params=(0.7, sigma_off), return_covariance=True
    )
    _, cov_cen = cluster_wl.get_gt(*args, return_covariance=True)
    assert_allclose(
        cov_misc,
        get_gt_covariance(
            cluster_wl,
            *args,
            window,
            csm.integrate_probe_function_in_mass(np.ones((1, 1)), window),
            counts,
            miscentering_params=(0.7, sigma_off),
        ),
        rtol=1e-12,
    )
    assert not np.allclose(cov_misc, cov_cen, rtol=1.0e-3, atol=0.0)

    print("    invalid inputs")
    # fractions outside [0, 1] or not summing to 1
    for miscentering_params in (
        (1.2, sigma_off),
        ((0.5, None), (0.3, sigma_off)),
        ((1.2, None), (-0.2, sigma_off)),
    ):
        with assert_raises(ValueError):
            cluster_wl.get_DeltaSigma(*args, miscentering_params=miscentering_params)
    # miscentering without a miscentered profile
    with assert_raises(ValueError):
        ClusterWeakLensing(
            cluster_wl.cluster_statitstics_modeling,
            cluster_wl.profile,
            halo_concentration=4.0,
        ).get_DeltaSigma(*args, miscentering_params=(0.7, sigma_off))
    # different overdensity of the centered and miscentered profiles
    with assert_raises(ValueError):
        ClusterWeakLensing(
            cluster_wl.cluster_statitstics_modeling,
            cluster_wl.profile,
            halo_concentration=4.0,
            miscentered_profile=EmulatorMiscenteredHaloProfile(
                cluster_wl.profile.halo_model_properties, overdensity_type="crit"
            ),
        )


def test_lensing_numerical_miscentered_profile():
    # the numerical miscentered profile can replace the emulator
    print("# Lensing profile with the numerical miscentered profile")

    cluster_wl_emu = _get_cluster_weak_lensing()
    cluster_wl = ClusterWeakLensing(
        cluster_wl_emu.cluster_statitstics_modeling,
        cluster_wl_emu.profile,
        halo_concentration=4.0,
        miscentered_profile=MiscenteredHaloProfile(
            cluster_wl_emu.profile.halo_model_properties, two_halo="sum"
        ),
    )
    args = (
        np.array([0.3, 0.5, 0.7]),
        np.array([20.0, 30.0, 60.0]),
        np.geomspace(0.3, 10.0, 6),
    )
    miscentering_params = ((0.6, None), (0.3, 0.1), (0.1, 0.4))
    gt = cluster_wl.get_gt(*args, miscentering_params=miscentering_params)
    assert gt.shape == (2, 2, 5)
    # emulator accuracy ~1e-2
    assert_allclose(
        gt,
        cluster_wl_emu.get_gt(*args, miscentering_params=miscentering_params),
        rtol=1e-2,
    )
