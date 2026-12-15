# import jax.numpy as np

import numpy as np
from numpy.testing import assert_allclose, assert_equal, assert_raises
from scipy.integrate import simpson
from scipy.stats import rayleigh

from cloelib.cosmology.camb_cosmology import CAMBBackground, CAMBLinearPerturbations
from cloelib.observables.halos.halo_abundance import CastroHaloAbundance
from cloelib.observables.halos.halo_profile import BMOHaloProfile, NFWHaloProfile
from cloelib.observables.halos.halo_model_properties import HaloModelProperties
from cloelib.observables.halos.halo_profile import (
    EmulatorMiscenteredHaloProfile,
    MiscenteredHaloProfile,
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


def _get_halo_model_properties(**kwargs):
    # Cosmology parameters
    print("# Cosmology parameters")
    _H0 = 67.7
    _h = _H0 / 100.0
    _omch2 = 0.12
    _ombh2 = 0.022
    _cosmo_pars = dict(
        H0=_H0,
        Omega_cdm0=_omch2 / _h**2,
        Omega_b0=_ombh2 / _h**2,
        Omega_k0=0.0,
        w0=-1.0,
        wa=0.0,
        ns=0.96,
        mnu=0.06,
        As=2e-9,
        gamma_MG=0.0,
        N_mnu=1,
    )

    background = CAMBBackground(**_cosmo_pars)
    perturbations = CAMBLinearPerturbations(background, np.linspace(0.0, 2.0, 100))

    return HaloModelProperties(perturbations, **kwargs)


def _get_castro():
    return CastroHaloAbundance(_get_halo_model_properties())


def test_array_shapes():
    # Profiles
    print("# Profiles ")
    _prof_kwargs = dict(
        two_halo="None",
    )

    profile_nfw = NFWHaloProfile(_get_halo_model_properties(), **_prof_kwargs)

    R_test = np.linspace(0.01, 1.0, 9)
    z_test = np.linspace(0.01, 0.5, 4)
    M_test = np.linspace(1e14, 5e14, 6)
    c_test = 4.0
    HS = _get_halo_model_properties()
    profile = NFWHaloProfile(HS)

    _kwargs = {"R": R_test, "z": z_test, "M": M_test}
    out_shape = (z_test.size, M_test.size, R_test.size)

    for radius_units in ("Mpc/h", "radians", "degrees", "arcmin", "arcsec"):
        print(radius_units)
        _kwargs["radius_units"] = radius_units

        _r, _z, _m = profile.surface_mass_density_args(**_kwargs)
        assert (_r * _z * _m).shape == out_shape

        _kwargs["c"] = c_test

        _kwargs["halo_bias"] = np.ones((z_test.size, M_test.size))

        for two_halo in ("None", "sum", "max"):
            profile_nfw.two_halo = two_halo

            assert profile_nfw.surface_mass_density(**_kwargs).shape == out_shape
            assert profile_nfw.excess_surface_mass_density(**_kwargs).shape == out_shape

        _kwargs.pop("halo_bias")
        _kwargs.pop("c")


def _test_profile(profile, reference_vals):
    R_test = np.array([1])
    z_test = np.linspace(0.01, 0.5, 4)
    M_test = np.array([5e14])
    c_test = 4.0
    z_sources_test = np.linspace(0.6, 1, 5)
    mean_z_cl_test = np.linspace(0.2, 1.0, 4)
    castro = _get_castro()
    halo_bias = castro.bias(z_test, M_test)

    print("    sigma_crit")
    assert_allclose(
        profile.sigma_crit(z_test, z_sources_test)[0],
        **reference_vals["sigma_crit"],
    )
    ind_tomo_bins = np.array(
        [
            profile.get_tomo_bin_index(mean_z_cl_test[i])
            for i in range(mean_z_cl_test.size)
        ]
    )
    print("    n_zs_norM")
    n_zs_norMs = np.array([profile.n_zs_norM(i) for i in ind_tomo_bins])
    assert_allclose(n_zs_norMs, **reference_vals["n_zs_norM"], atol=1.0e-5)
    print("    n_zs")
    nzs = np.array(
        [
            profile.n_zs(z_sources_test, ind_tomo_bins[i])
            for i in range(mean_z_cl_test.size)
        ]
    )
    assert_allclose(nzs, **reference_vals["n_zs"], atol=1.0e-5)
    print("    sigma_crit_inv_eff")
    # sources selected at the true redshift: tomographic bins 1, 3, 4, 5
    z_true_test = np.linspace(0.2, 1.0, 4)
    assert_equal(
        [profile.get_tomo_bin_index(z_true) for z_true in z_true_test], [1, 3, 4, 5]
    )
    assert_allclose(
        profile.sigma_crit_inv_eff(z_true_test),
        **reference_vals["sigma_crit_inv_eff"],
    )
    # larger signal for the clusters just above an edge - Delta_z (one bin less,
    # the sources in front of the cluster are removed); above the last one there
    # are no sources (tested below)
    for z_edge in profile.z_min_tomo_bin[:-1] - 0.05:
        below, above = profile.sigma_crit_inv_eff(
            np.array([z_edge - 1e-6, z_edge + 1e-6])
        )
        assert above > below > 0.0
    print("    sigma_crit_inv_eff without sources behind the cluster")
    # no tomographic bin with lower edge above z + Delta_z, or z >= zs_max: zero
    assert profile.get_tomo_bin_index(profile.z_min_tomo_bin[-1]) is None
    z_lens_edge = np.array(
        [0.5, profile.z_min_tomo_bin[-1], profile.zs_max, profile.zs_max + 0.1]
    )
    sigma_crit_inv_eff = profile.sigma_crit_inv_eff(z_lens_edge)
    assert np.all(np.isfinite(sigma_crit_inv_eff))
    assert sigma_crit_inv_eff[0] > 0.0
    assert_equal(sigma_crit_inv_eff[1:], 0.0)
    print("    surface_mass_density")
    assert_allclose(
        profile.surface_mass_density(R_test, z_test, M_test, c_test)[:, 0, 0],
        **reference_vals["surface_mass_density"],
    )
    print("    excess_surface_mass_density")
    assert_allclose(
        profile.excess_surface_mass_density(R_test, z_test, M_test, c_test)[:, 0, 0],
        **reference_vals["excess_surface_mass_density"],
    )
    print("    _surface_mass_density_2h")
    profile_2h = (
        profile.halo_model_properties.surface_mass_density_2h(R_test, z_test)[
            :, np.newaxis, :
        ]
        * halo_bias[:, :, np.newaxis]
    )
    assert_allclose(
        profile_2h[:, 0, 0],
        **reference_vals["surface_mass_density_2h"],
    )
    print("    _excess_surface_mass_density_2h")
    profile_2h = (
        profile.halo_model_properties.excess_surface_mass_density_2h(R_test, z_test)[
            :, np.newaxis, :
        ]
        * halo_bias[:, :, np.newaxis]
    )
    assert_allclose(
        profile_2h[:, 0, 0],
        **reference_vals["excess_surface_mass_density_2h"],
    )


def test_profiles():
    # Profiles
    print("# Profiles ")

    print("  NFW")
    _prof_kwargs = dict(
        two_halo="None",
    )
    profile_nfw = NFWHaloProfile(_get_halo_model_properties(), **_prof_kwargs)
    profile_nfw.set_source_redshift_distribution(**_NZ_KWARGS, zs_max=2.0)
    _reference_vals = {
        # All validation values have to be updated with extarnal values
        "sigma_crit": {
            "desired": [
                57269.705861,
                57134.890066,
                57034.779821,
                56957.599339,
                56896.34007,
            ],
            "rtol": 1e-5,
        },
        # external values (scipy.stats.skewnorm), tomographic bins 1, 3, 4, 5
        "n_zs_norM": {
            "desired": [1.04263605, 1.1052296, 1.22485153, 1.5682325],
            "rtol": 1e-5,
        },
        "n_zs": {
            "desired": [
                [0.8297683, 0.85528035, 0.8339634, 0.78143239, 0.71159758],
                [0.29190245, 0.5992073, 0.84143889, 0.92745608, 0.9132132],
                [0.08161356, 0.18759727, 0.34873944, 0.53502114, 0.69604213],
                [0.05745887, 0.08999008, 0.1344094, 0.19160809, 0.26094458],
            ],
            "rtol": 1e-5,
        },
        # external values: independent integration with the same cosmology and n(z)
        "sigma_crit_inv_eff": {
            "desired": [1.868098e-04, 2.474147e-04, 2.033727e-04, 1.513822e-04],
            "rtol": 1e-4,
        },
        "surface_mass_density": {
            "desired": [57.782346, 60.278322, 62.62685, 64.791899],
            "rtol": 1e-3,
        },
        "excess_surface_mass_density": {
            "desired": [85.397604, 94.3122, 103.483482, 112.700292],
            "rtol": 1e-3,
        },
        "surface_mass_density_2h": {
            "desired": [13.316477, 16.810355, 20.655992, 24.778575],
            "rtol": 1e-3,
        },
        "excess_surface_mass_density_2h": {
            "desired": [1.520876, 2.16498, 2.853623, 3.655179],
            "rtol": 1e-3,
        },
    }
    _test_profile(profile_nfw, _reference_vals)

    print("  BMO")
    _reference_vals.update(
        # All validation values have to be updated with extarnal values
        {
            "surface_mass_density": {
                "desired": [49.754672, 50.309348, 50.479286, 50.276593],
                "rtol": 1e-3,
            },
            "excess_surface_mass_density": {
                "desired": [90.134602, 99.25608, 108.537932, 117.745383],
                "rtol": 1e-3,
            },
        }
    )

    _prof_kwargs = dict(
        two_halo="None",
        trunc_fact=3.0,
    )
    profile_bmo = BMOHaloProfile(_get_halo_model_properties(), **_prof_kwargs)
    profile_bmo.set_source_redshift_distribution(**_NZ_KWARGS, zs_max=2.0)
    _test_profile(profile_bmo, _reference_vals)


def test_source_redshift_distribution():
    print("# Source redshift distribution")
    halo_model_properties = _get_halo_model_properties()
    nz_kwargs = dict(
        mean_nz=np.array([0.3, 0.6]),
        sigma_nz=np.array([0.5, 0.7]),
        alpha_nz=np.array([2.0, 3.0]),
        z_min_tomo_bin=np.array([0.5, 0.9]),
    )
    z = np.array([0.3, 0.5])

    for profile_class in (
        NFWHaloProfile,
        BMOHaloProfile,
        EmulatorMiscenteredHaloProfile,
    ):
        print(f"  {profile_class.__name__}")
        profile = profile_class(halo_model_properties)
        # without the source redshift distribution: no lensing efficiency
        for method, args in (
            (profile.sigma_crit_inv_eff, (z,)),
            (profile.get_tomo_bin_index, (0.4,)),
            (profile.n_zs, (z, 0)),
            (profile.n_zs_norM, (0,)),
        ):
            with assert_raises(ValueError):
                method(*args)
        # default zs_max (3) beyond the tabulated distances (z < 2)
        with assert_raises(ValueError):
            profile.set_source_redshift_distribution(**nz_kwargs)
        # the parameters are set in the parent class, that uses them
        profile.set_source_redshift_distribution(**nz_kwargs, zs_max=2.0)
        for name, value in nz_kwargs.items():
            assert_equal(getattr(profile, name), value)
        assert (profile.zs_max, profile.Delta_z, profile.z_grid_size) == (2.0, 0.05, 50)
        assert profile.get_tomo_bin_index(0.4) == 0
        assert profile.get_tomo_bin_index(0.6) == 1
        # different source samples: different lensing efficiency
        reference = profile_class(halo_model_properties)
        reference.set_source_redshift_distribution(**_NZ_KWARGS, zs_max=2.0)
        assert np.all(profile.sigma_crit_inv_eff(z) != reference.sigma_crit_inv_eff(z))
        # second moment of the inverse critical surface density, for the reduced
        # shear: direct integration, and <Sigma_crit^-2> >= <Sigma_crit^-1>^2
        sig_crit_inv_2 = profile.sigma_crit_inv_eff(z, power=2)
        for ind, z_cl in enumerate(z):
            ind_tomo_bin = profile.get_tomo_bin_index(z_cl)
            z_s = np.linspace(z_cl, profile.zs_max, profile.z_grid_size)
            z_s[-1] = profile.zs_max - 1.0e-5
            with np.errstate(divide="ignore", invalid="ignore"):
                integrand = (
                    profile.n_zs(z_s, ind_tomo_bin)
                    / profile.sigma_crit(np.array([z_cl]), z_s)[0] ** 2
                )
            assert_allclose(
                sig_crit_inv_2[ind],
                profile.n_zs_norM(ind_tomo_bin)
                * simpson(np.nan_to_num(integrand, nan=0.0, posinf=0.0), x=z_s),
                rtol=1e-12,
            )
        assert np.all(sig_crit_inv_2 >= profile.sigma_crit_inv_eff(z) ** 2)
        # Delta_z and z_grid_size
        wide = profile_class(halo_model_properties)
        wide.set_source_redshift_distribution(
            zs_max=2.0, Delta_z=0.15, z_grid_size=200, **nz_kwargs
        )
        assert wide.get_tomo_bin_index(0.4) == 1
        # same source samples for z, finer quadrature
        assert_allclose(
            wide.sigma_crit_inv_eff(z), profile.sigma_crit_inv_eff(z), rtol=1e-3
        )
        # inconsistent number of tomographic bins
        with assert_raises(ValueError):
            profile.set_source_redshift_distribution(
                **{**nz_kwargs, "z_min_tomo_bin": np.array([0.5])}, zs_max=2.0
            )

    # default zs_max, with distances tabulated up to z = 3
    profile = NFWHaloProfile(
        HaloModelProperties(
            halo_model_properties.perturbations,
            interpolate_pk=False,
            z=np.linspace(1.0e-5, 3.0, 100),
        )
    )
    profile.set_source_redshift_distribution(**nz_kwargs)
    assert profile.zs_max == 3.0
    assert np.all(profile.sigma_crit_inv_eff(z) > 0.0)


def _test_misc_profile(profile, reference_vals):
    r"""
    Test miscentered Sigma_off and DeltaSigma_off profiles against benchmark
    values.

    Parameters
    ----------
    profile : MiscBMOHaloProfileEmu
        Instantiated emulator profile object.
    reference_vals : dict
        Dictionary with keys ``"surface_mass_density"`` and
        ``"excess_surface_mass_density"``, each containing ``"desired"``
        (h Msun / pc²) and ``"rtol"``.
    """
    # Input grid matching the benchmark generation
    R_test = 10.0 ** np.arange(2.0, 4.5, 0.05) / 1.0e3  # physical Mpc/h, (50,)
    z_test = np.array([1.0])  # (1,)
    M_test = np.array([1.0e14])  # Msun/h, (1,)
    c_test = 2.0
    sigma_off_test = 0.4  # physical Mpc/h

    out_shape = (z_test.size, M_test.size, R_test.size)  # (1, 1, 50)

    print("    surface_mass_density (misc)")
    Sigma_off = profile.surface_mass_density(
        R_test, z_test, M_test, c_test, sigma_off_test
    )
    assert Sigma_off.shape == out_shape, (
        f"surface_mass_density shape mismatch: got {Sigma_off.shape}, "
        f"expected {out_shape}"
    )
    assert_allclose(Sigma_off[0, 0, :], **reference_vals["surface_mass_density"])

    print("    excess_surface_mass_density (misc)")
    DeltaSigma_off = profile.excess_surface_mass_density(
        R_test, z_test, M_test, c_test, sigma_off_test
    )
    assert DeltaSigma_off.shape == out_shape, (
        f"excess_surface_mass_density shape mismatch: got {DeltaSigma_off.shape}, "
        f"expected {out_shape}"
    )
    assert_allclose(
        DeltaSigma_off[0, 0, :], **reference_vals["excess_surface_mass_density"]
    )


def test_misc_profile():
    r"""
    Integration test for MiscBMOHaloProfileEmu.

    Benchmark arrays were produced at:
        M = 1e14 Msun/h,  z = 1.0,  c = 2.0,  sigma_off = 0.4 Mpc/h,
        H0 = 67.7,  omch2 = 0.120,  ombh2 = 0.022
        R = 10^arange(2, 4.5, 0.05) / 1e3  physical Mpc/h.

    The benchmark values are in units of Msun h / physical Mpc², which
    convert to h Msun / pc² via the factor 1e-12
    (1 Mpc = 1e6 pc  →  1/Mpc² = 1e-12/pc²).

    Weights are loaded automatically from EmuNetWeights (no path arguments
    required).
    """
    print("# MiscBMOHaloProfileEmu")

    # Benchmark in Msun h / physical Mpc²; convert to h Msun / pc² via 1e-12.
    _sigma_off_mpc2 = np.array(
        [
            1.03437782e14,
            1.02892023e14,
            1.02208253e14,
            1.01353450e14,
            1.00287558e14,
            9.89624947e13,
            9.73213312e13,
            9.52978910e13,
            9.28171457e13,
            8.97969655e13,
            8.61519774e13,
            8.18004608e13,
            7.66752572e13,
            7.07393939e13,
            6.40062278e13,
            5.65620751e13,
            4.85863345e13,
            4.03605128e13,
            3.22550638e13,
            2.46848866e13,
            1.80343758e13,
            1.25710012e13,
            8.38335067e12,
            5.37794615e12,
            3.33890203e12,
            2.01484296e12,
            1.18579349e12,
            6.81083267e11,
            3.82348622e11,
            2.10344854e11,
            1.13748288e11,
            6.06457586e10,
            3.19638895e10,
            1.66916789e10,
            8.65202212e09,
            4.45809141e09,
            2.28611968e09,
            1.16779650e09,
            5.94661984e08,
            3.02036626e08,
            1.53086286e08,
            7.74570941e07,
            3.91348831e07,
            1.97492122e07,
            9.95643275e06,
            5.01528637e06,
            2.52454382e06,
            1.27002555e06,
            6.38591907e05,
            3.20958012e05,
        ]
    )

    _dsigma_off_mpc2 = np.array(
        [
            1.21628769e12,
            1.49424755e12,
            1.84603967e12,
            2.26596256e12,
            2.79707329e12,
            3.44687095e12,
            4.25073964e12,
            5.24109630e12,
            6.42031402e12,
            7.83788536e12,
            9.52616609e12,
            1.14948945e13,
            1.37443295e13,
            1.62413303e13,
            1.89310467e13,
            2.17273282e13,
            2.44462940e13,
            2.68214658e13,
            2.84883561e13,
            2.93805054e13,
            2.92776593e13,
            2.81449114e13,
            2.60604369e13,
            2.33498010e13,
            2.03703578e13,
            1.73444167e13,
            1.45191592e13,
            1.19739835e13,
            9.78197961e12,
            7.91753709e12,
            6.37809774e12,
            5.11051992e12,
            4.08501406e12,
            3.25849912e12,
            2.59579994e12,
            2.06687228e12,
            1.64387867e12,
            1.30401149e12,
            1.04122801e12,
            8.23317572e11,
            6.55088494e11,
            5.19934196e11,
            4.13581168e11,
            3.28310063e11,
            2.60977427e11,
            2.07169421e11,
            1.64662861e11,
            1.30755777e11,
            1.03861854e11,
            8.25733749e10,
        ]
    )

    _reference_vals = {
        "surface_mass_density": {
            "desired": _sigma_off_mpc2 * 1.0e-12,  # h Msun / pc²
            "rtol": 1e-2,  # emulator-level accuracy (~1%)
        },
        "excess_surface_mass_density": {
            "desired": _dsigma_off_mpc2 * 1.0e-12,  # h Msun / pc²
            "rtol": 1.5e-2,
        },
    }

    profile_misc = EmulatorMiscenteredHaloProfile(_get_halo_model_properties())
    profile_misc.set_weights()
    _test_misc_profile(profile_misc, _reference_vals)


def test_misc_profile_2h():
    # Miscentered profile (emulator) with miscentered 2-halo term
    print("# EmulatorMiscenteredHaloProfile with 2-halo term")

    R_test = np.array([0.1, 0.3, 1.0, 3.0])  # Mpc/h, below and above sigma_off
    z_test = np.linspace(0.01, 0.5, 4)
    M_test = np.array([5e14])
    c_test = 4.0
    sigma_off_test = 0.2  # Mpc/h
    halo_bias = _get_castro().bias(z_test, M_test)

    # k up to 100 h/Mpc: the default k range (k < 10 h/Mpc) is not enough to
    # converge the 2-halo excess surface density at R < 1 Mpc/h
    profile = EmulatorMiscenteredHaloProfile(
        _get_halo_model_properties(k=np.geomspace(1e-4, 100.0, 1000)),
        two_halo="None",
    )
    profile.set_weights()

    # Shape (z_test.size, R_test.size), units h * Msun / pc**2.
    # The 2-halo terms are unbiased (divided by the halo bias). Their tolerance
    # accounts for the accuracy of the k integration (quad_vec, epsrel=1e-1).
    # The 1-halo tolerance accounts for the ~0.1% difference between the virial
    # overdensity used here and the flat LCDM one used to generate the reference values.
    _reference_vals = {
        "surface_mass_density_1h": {
            "desired": [
                [431.653054, 295.611906, 52.419616, 3.554117],
                [479.717595, 325.194688, 53.507305, 3.148945],
                [531.988558, 353.716848, 53.874628, 2.753409],
                [582.963035, 381.765723, 54.095692, 2.390876],
            ],
            "rtol": 3e-3,
        },
        "excess_surface_mass_density_1h": {
            "desired": [
                [12.205999, 71.193244, 83.252068, 22.898200],
                [14.048267, 81.693802, 92.114262, 24.005986],
                [16.073981, 93.118577, 100.776741, 24.936328],
                [18.144897, 104.940648, 109.466341, 25.723668],
            ],
            "rtol": 3e-3,
        },
        "surface_mass_density_2h_off": {
            "desired": [
                [4.003221, 3.847079, 3.085107, 2.021469],
                [4.469531, 4.277211, 3.358121, 2.117295],
                [4.805877, 4.580837, 3.525509, 2.143991],
                [5.038332, 4.784210, 3.613157, 2.123500],
            ],
            "rtol": 3e-3,
        },
        "excess_surface_mass_density_2h_off": {
            "desired": [
                [0.174915, 0.209994, 0.353412, 0.484904],
                [0.215827, 0.258248, 0.425028, 0.563453],
                [0.253030, 0.301783, 0.486686, 0.625086],
                [0.286278, 0.340393, 0.538682, 0.671786],
            ],
            "rtol": 3e-3,
        },
    }

    Sigma_1h = profile.surface_mass_density(
        R_test, z_test, M_test, c_test, sigma_off_test
    )
    DeltaSigma_1h = profile.excess_surface_mass_density(
        R_test, z_test, M_test, c_test, sigma_off_test
    )
    Sigma_2h = profile.surface_mass_density_2h_off_semiapprox(
        R_test, z_test, sigma_off_test
    )
    DeltaSigma_2h = profile.excess_surface_mass_density_2h_off_semiapprox(
        R_test, z_test, sigma_off_test
    )

    # 2-halo inclusion, for the two forms of the miscentered 2-halo term
    misc_2h = {
        "exact": (
            profile.surface_mass_density_2h_off(R_test, z_test, sigma_off_test),
            profile.excess_surface_mass_density_2h_off(R_test, z_test, sigma_off_test),
        ),
        "semiapprox": (Sigma_2h, DeltaSigma_2h),
    }
    for two_halo_miscentering, (Sigma_2h_form, DeltaSigma_2h_form) in misc_2h.items():
        profile.two_halo_miscentering = two_halo_miscentering
        for two_halo in ("sum", "max"):
            print(f"    two_halo = {two_halo}, {two_halo_miscentering}")
            profile.two_halo = two_halo
            combine = np.add if two_halo == "sum" else np.maximum

            assert_allclose(
                profile.surface_mass_density(
                    R_test, z_test, M_test, c_test, sigma_off_test, halo_bias=halo_bias
                ),
                combine(
                    Sigma_1h,
                    Sigma_2h_form[:, np.newaxis, :] * halo_bias[:, :, np.newaxis],
                ),
                rtol=1e-10,
            )
            assert_allclose(
                profile.excess_surface_mass_density(
                    R_test, z_test, M_test, c_test, sigma_off_test, halo_bias=halo_bias
                ),
                combine(
                    DeltaSigma_1h,
                    DeltaSigma_2h_form[:, np.newaxis, :] * halo_bias[:, :, np.newaxis],
                ),
                rtol=1e-10,
            )
    # semi-approximated vs exact form
    print(
        "    semiapprox / exact - 1, Sigma: %.1e, DeltaSigma: %.1e"
        % (
            np.abs(Sigma_2h / misc_2h["exact"][0] - 1.0).max(),
            np.abs(DeltaSigma_2h / misc_2h["exact"][1] - 1.0).max(),
        )
    )
    with assert_raises(ValueError):
        EmulatorMiscenteredHaloProfile(
            _get_halo_model_properties(), two_halo_miscentering="approx"
        )

    # the 2-halo term needs the halo bias
    assert_raises(
        ValueError,
        profile.surface_mass_density,
        R_test,
        z_test,
        M_test,
        c_test,
        sigma_off_test,
    )

    # angular radii and several masses: profile shape (z, M, R)
    M_two = np.array([2e14, 5e14])
    R_arcmin = np.array([1.0, 3.0, 10.0])
    for get_profile in (
        profile.surface_mass_density,
        profile.excess_surface_mass_density,
    ):
        assert get_profile(
            R_arcmin,
            z_test,
            M_two,
            c_test,
            sigma_off_test,
            halo_bias=_get_castro().bias(z_test, M_two),
            radius_units="arcmin",
        ).shape == (z_test.size, M_two.size, R_arcmin.size)

    # Comparison with external values
    _computed_vals = {
        "surface_mass_density_1h": Sigma_1h[:, 0, :],
        "excess_surface_mass_density_1h": DeltaSigma_1h[:, 0, :],
        "surface_mass_density_2h_off": Sigma_2h,
        "excess_surface_mass_density_2h_off": DeltaSigma_2h,
    }
    for key, vals in _reference_vals.items():
        print("    %s" % key)
        assert_allclose(_computed_vals[key], **vals)


def test_numerical_misc_profile():
    # Miscentered profile from the exact average over the offsets (numerical)
    print("# MiscenteredHaloProfile")

    R_test = np.array([0.1, 0.3, 1.0, 3.0])  # Mpc/h, below and above sigma_off
    z_test = np.linspace(0.01, 0.5, 4)
    M_test = np.array([5e14])
    c_test = 4.0
    sigma_off_test = 0.2  # Mpc/h
    halo_model_properties = _get_halo_model_properties()

    # Brute-force average of the centered profile over the Rayleigh offsets
    # (Gauss-Legendre, u = R_off / sigma_off < 10, 2000 points) and the angles
    # (800 points), converged to 5e-6 (Sigma) and 1e-4 (DeltaSigma); DeltaSigma
    # from the mean of Sigma_off within R on a logarithmic grid (801 points).
    # Shape (z_test.size, R_test.size), units h * Msun / pc**2.
    _reference_vals = {
        "BMO": {
            "surface_mass_density": [
                [431.410275, 295.528657, 52.612942, 3.546121],
                [480.154306, 324.211097, 53.480601, 3.142944],
                [531.206843, 353.574821, 53.965562, 2.750462],
                [583.391446, 382.912898, 54.071041, 2.384887],
            ],
            "excess_surface_mass_density": [
                [11.575911, 70.909204, 83.370477, 22.922049],
                [13.344890, 81.279142, 91.952586, 23.961903],
                [15.268897, 92.471498, 100.717328, 24.897940],
                [17.307572, 104.241971, 109.443469, 25.714494],
            ],
        },
        "NFW": {
            "surface_mass_density": [
                [417.058609, 289.638554, 60.375891, 9.030742],
                [465.438537, 319.145914, 63.145308, 9.188725],
                [516.430059, 349.707938, 65.767787, 9.331832],
                [568.910634, 380.635751, 68.199892, 9.459282],
            ],
            "excess_surface_mass_density": [
                [10.850698, 66.501347, 79.002380, 23.958023],
                [12.512680, 76.260424, 87.383480, 25.545426],
                [14.322048, 86.807998, 96.032629, 27.123311],
                [16.241445, 97.918546, 104.750099, 28.660180],
            ],
        },
    }
    for profile_model, reference in _reference_vals.items():
        print(f"    {profile_model}")
        profile = MiscenteredHaloProfile(
            halo_model_properties, profile_model=profile_model
        )
        Sigma_off = profile.surface_mass_density(
            R_test, z_test, M_test, c_test, sigma_off_test
        )
        DeltaSigma_off = profile.excess_surface_mass_density(
            R_test, z_test, M_test, c_test, sigma_off_test
        )
        assert Sigma_off.shape == DeltaSigma_off.shape == (4, 1, 4)
        assert_allclose(
            Sigma_off[:, 0, :], reference["surface_mass_density"], rtol=1e-3
        )
        # 5e-3 at R = sigma_off / 2, where DeltaSigma is small
        assert_allclose(
            DeltaSigma_off[:, 0, :1],
            np.array(reference["excess_surface_mass_density"])[:, :1],
            rtol=6e-3,
        )
        assert_allclose(
            DeltaSigma_off[:, 0, 1:],
            np.array(reference["excess_surface_mass_density"])[:, 1:],
            rtol=1e-3,
        )

    # same profile as the emulator, within the emulator accuracy
    print("    vs EmulatorMiscenteredHaloProfile")
    profile = MiscenteredHaloProfile(halo_model_properties)
    profile_emu = EmulatorMiscenteredHaloProfile(halo_model_properties)
    profile_emu.set_weights()
    for func, func_emu, rtol in (
        (profile.surface_mass_density, profile_emu.surface_mass_density, 1e-2),
        (
            profile.excess_surface_mass_density,
            profile_emu.excess_surface_mass_density,
            1e-2,
        ),
    ):
        assert_allclose(
            func(R_test[1:], z_test, M_test, c_test, sigma_off_test),
            func_emu(R_test[1:], z_test, M_test, c_test, sigma_off_test),
            rtol=rtol,
        )

    # miscentered 2-halo term, as in the emulator
    print("    2-halo term")
    halo_bias = _get_castro().bias(z_test, M_test)
    Sigma_1h = profile.surface_mass_density(
        R_test, z_test, M_test, c_test, sigma_off_test
    )
    DeltaSigma_1h = profile.excess_surface_mass_density(
        R_test, z_test, M_test, c_test, sigma_off_test
    )
    profile.two_halo = "sum"
    assert_allclose(
        profile.surface_mass_density(
            R_test, z_test, M_test, c_test, sigma_off_test, halo_bias=halo_bias
        ),
        Sigma_1h
        + profile.surface_mass_density_2h_off(R_test, z_test, sigma_off_test)[
            :, np.newaxis, :
        ]
        * halo_bias[:, :, np.newaxis],
        rtol=1e-10,
    )
    assert_allclose(
        profile.excess_surface_mass_density(
            R_test, z_test, M_test, c_test, sigma_off_test, halo_bias=halo_bias
        ),
        DeltaSigma_1h
        + profile.excess_surface_mass_density_2h_off(R_test, z_test, sigma_off_test)[
            :, np.newaxis, :
        ]
        * halo_bias[:, :, np.newaxis],
        rtol=1e-10,
    )

    # angular radii correspond to physical radii depending on z; several masses
    print("    angular radii")
    profile = MiscenteredHaloProfile(halo_model_properties)
    theta = np.geomspace(1.0, 20.0, 5)  # arcmin
    z_two, M_two = np.array([0.3, 0.6]), np.array([1.0e14, 5.0e14])
    D_A = halo_model_properties.angular_diameter_distance(z_two) * profile.background.h
    for func in (profile.surface_mass_density, profile.excess_surface_mass_density):
        out = func(theta, z_two, M_two, c_test, sigma_off_test, radius_units="arcmin")
        assert out.shape == (z_two.size, M_two.size, theta.size)
        for i in range(z_two.size):
            assert_allclose(
                out[i],
                func(
                    np.radians(theta / 60.0) * D_A[i],
                    z_two[i : i + 1],
                    M_two,
                    c_test,
                    sigma_off_test,
                )[0],
                rtol=1e-8,
            )

    # invalid arguments
    with assert_raises(ValueError):
        MiscenteredHaloProfile(halo_model_properties, profile_model="Einasto")
    with assert_raises(ValueError):
        profile.surface_mass_density(R_test, z_test, M_test, c_test, 0.0)


def test_miscentered_2h_convolution():
    # Exact average of the 2-halo term over a Rayleigh distribution of the offsets
    print("# Miscentered 2-halo term (convolution)")

    halo_model_properties = _get_halo_model_properties(
        k=np.geomspace(1e-4, 100.0, 1000)
    )
    profile = EmulatorMiscenteredHaloProfile(halo_model_properties)
    R_test = np.array([0.1, 0.3, 1.0, 3.0, 10.0])  # Mpc/h
    z_test = np.array([0.3, 0.8])
    sigma_off = 0.2  # Mpc/h

    print("    Sigma vs brute-force average")
    Sigma_off = profile.surface_mass_density_2h_off(R_test, z_test, sigma_off)
    ln_roff = np.linspace(
        np.log(rayleigh.ppf(1.0e-4, scale=sigma_off)),
        np.log(rayleigh.ppf(1.0 - 1.0e-4, scale=sigma_off)),
        120,
    )
    roff = np.exp(ln_roff)
    theta = np.linspace(0.0, 2.0 * np.pi, 121)
    dist = np.sqrt(
        R_test[None, :, None] ** 2.0
        + roff[:, None, None] ** 2.0
        + 2.0
        * R_test[None, :, None]
        * roff[:, None, None]
        * np.cos(theta)[None, None, :]
    )
    Sigma_dist = halo_model_properties.surface_mass_density_2h(
        dist.ravel(), z_test
    ).reshape((z_test.size,) + dist.shape)
    weights = (rayleigh.pdf(roff, scale=sigma_off) * roff)[None, :, None]
    Sigma_brute = np.trapezoid(
        np.trapezoid(Sigma_dist, theta, axis=-1) / (2.0 * np.pi) * weights,
        ln_roff,
        axis=1,
    )
    assert_allclose(Sigma_off, Sigma_brute, rtol=1e-3)

    print("    DeltaSigma for a small offset vs the centered J2 Hankel transform")
    DeltaSigma_off = profile.excess_surface_mass_density_2h_off(R_test, z_test, 0.005)
    assert_allclose(
        DeltaSigma_off,
        halo_model_properties.excess_surface_mass_density_2h(R_test, z_test),
        atol=2e-3 * halo_model_properties.surface_mass_density_2h(R_test, z_test).max(),
    )

    print("    angular radius units")
    D_A = (
        halo_model_properties.angular_diameter_distance(z_test)
        * halo_model_properties.background.h
    )
    R_arcmin = np.degrees(R_test[1] / D_A[0]) * 60.0 * np.ones(2)
    assert_allclose(
        profile.surface_mass_density_2h_off(
            R_arcmin, z_test[:1], sigma_off, radius_units="arcmin"
        )[0],
        Sigma_off[0, 1],
        rtol=1e-6,
    )
