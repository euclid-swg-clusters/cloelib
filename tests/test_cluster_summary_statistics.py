# import jax.numpy as np
import time

import benchmark_values
import numpy as np
from numpy.testing import assert_allclose

from cloelib.cosmology.camb_cosmology import CAMBBackground, CAMBLinearPerturbations
from cloelib.observables.halos.halo_abundance import CastroHaloAbundance
from cloelib.observables.halos.halo_clustering import TwoPoint3DHaloClustering
from cloelib.observables.halos.halo_mass_observable import (
    LognormalPowerLawHaloMassObservable,
)
from cloelib.observables.halos.halo_profile import NFWHaloProfile
from cloelib.observables.halos.halo_model_properties import HaloModelProperties
from cloelib.observables.halos.selection_function import (
    GaussianSelectionFunction,
    NumericalSelectionFunction,
)
from cloelib.summary_statistics.clusters import (
    ClusterClustering,
    ClusterCounts,
    ClusterCovariance,
    ClusterStatisticsModeling,
    ClusterWeakLensing,
    ClusterWeakLensingCovariance,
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


def get_sf_gaussian(**sel_pars):
    sf_counts = GaussianSelectionFunction(
        **sel_pars,
        lambda_tab_integ=[31, 31, 31, 51],
        z_tab_integ=31,
    )
    sf_profiles = GaussianSelectionFunction(
        **sel_pars,
        lambda_tab_integ=[31, 31, 31, 51],
        z_tab_integ=31,
    )
    sf_clustering = GaussianSelectionFunction(
        **sel_pars,
        lambda_tab_integ=[31, 51],
        z_tab_integ=31,
    )
    return sf_counts, sf_profiles, sf_clustering


def _gen_gaussian_selcl_data(gaussian_sf, arrays):
    sel_cl_data = {"arrays": arrays}

    sel_cl_data["step_size"] = {
        "z_obs": (
            sel_cl_data["arrays"]["z_obs"][1:] - sel_cl_data["arrays"]["z_obs"][:-1]
        ).mean(),
        "lambda_obs": (
            sel_cl_data["arrays"]["lambda_obs"][1:]
            - sel_cl_data["arrays"]["lambda_obs"][:-1]
        ).mean(),
    }
    sel_cl_data["area_tile"] = np.ones(3)

    # tables
    def _prob_func(zob, lob, ztr, ltr, alpha):
        return (
            gaussian_sf._prob_lambda_obs(
                ztr[:, None, None], ltr[None, :, None], lob[None, None, :]
            ).transpose(2, 0, 1)[None, None, :, :, :]
            * gaussian_sf._prob_z_obs(
                zob[:, None, None], lob[None, :, None], ztr[None, None, :]
            )[None, :, :, :, None]
            * alpha[:, None, None, None, None]
        )

    sel_cl_data["tables"] = {
        "prob_lambda_z_obs": _prob_func(
            sel_cl_data["arrays"]["z_obs"],
            sel_cl_data["arrays"]["lambda_obs"],
            sel_cl_data["arrays"]["z_true"],
            sel_cl_data["arrays"]["lambda_true"],
            sel_cl_data["area_tile"],
        ),
        "completeness": np.ones(
            (
                sel_cl_data["area_tile"].size,
                sel_cl_data["arrays"]["z_true"].size,
                sel_cl_data["arrays"]["lambda_true"].size,
            )
        ),
        "purity": np.ones(
            (
                sel_cl_data["area_tile"].size,
                sel_cl_data["arrays"]["z_obs"].size,
                sel_cl_data["arrays"]["lambda_obs"].size,
            )
        ),
    }

    return sel_cl_data


def get_sf_interp(**sel_pars):
    test_arrays = {
        "z_true": np.linspace(0.05 + 1e-5, 2.0 - 1e-5, 40),
        "lambda_true": np.geomspace(5.0, 250.0, 51),
        "z_obs": np.linspace(0.2, 1.8, 81),
        "lambda_obs": np.linspace(20, 500, 481),
    }
    print("Test with gaussian input data")
    gaussian_sf = GaussianSelectionFunction(
        **sel_pars,
        lambda_tab_integ=[31, 31, 31, 51],
        z_tab_integ=31,
    )

    sel_cl_data = _gen_gaussian_selcl_data(gaussian_sf, test_arrays)

    sf_counts = NumericalSelectionFunction(
        halo_mass_observable=sel_pars["halo_mass_observable"],
        sel_cl_data=sel_cl_data,
        prob_contains_completeness=False,
        extrapolate=0,
    )
    sf_profiles = NumericalSelectionFunction(
        halo_mass_observable=sel_pars["halo_mass_observable"],
        sel_cl_data=sel_cl_data,
        prob_contains_completeness=False,
        extrapolate=0,
    )
    sf_clustering = NumericalSelectionFunction(
        halo_mass_observable=sel_pars["halo_mass_observable"],
        sel_cl_data=sel_cl_data,
        prob_contains_completeness=False,
        extrapolate=0,
    )
    sf_counts.scatter_z_obs = gaussian_sf.scatter_z_obs
    sf_profiles.scatter_z_obs = gaussian_sf.scatter_z_obs
    sf_clustering.scatter_z_obs = gaussian_sf.scatter_z_obs

    return sf_counts, sf_profiles, sf_clustering


###########
# Cosmology
###########

print("# Cosmology parameters")
t0 = time.time()
_cosmo_pars = dict(
    H0=67.0,
    Omega_cdm0=0.12 / 0.67**2,
    Omega_b0=0.022 / 0.67**2,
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

_cosmo_pars_fid = {**_cosmo_pars}
_cosmo_pars_fid["H0"] = 73.0
background_fid = CAMBBackground(**_cosmo_pars_fid)
print(f"cosmo     :  {time.time() - t0:.4f} seconds")

#############
# Observables
#############


def get_observables(
    get_sf,
    interp_k_arr=np.geomspace(1e-4, 10, 500),
    interp_lambda_true_arr=np.geomspace(5.0, 250.0, 51),
    interp_mass_arr=np.logspace(12.0, 16.0, 51),
    interp_ztrue_arr=np.linspace(1.0e-5, 6.0 - 1.0e-5, 200),
    area=10313,
    z_obs_nc_edges=np.linspace(0.2, 1.8, 9),
):
    t0 = time.time()

    halo_model_prop = HaloModelProperties(
        perturbations,
        z=interp_ztrue_arr,
        k=interp_k_arr,
    )
    halo_abundance = CastroHaloAbundance(halo_model_properties=halo_model_prop)
    halo_profile = NFWHaloProfile(halo_model_prop, two_halo="None")
    halo_profile.set_source_redshift_distribution(**_NZ_KWARGS, zs_max=2.0)
    halo_clustering = TwoPoint3DHaloClustering(halo_model_prop, background_fid)

    # set a selection function per probe
    sf_counts, sf_profiles, sf_clustering = get_sf(
        sig_lambda_norm=0.9,
        sig_lambda_z=0.1,
        sig_lambda_exponent=0.4,
        sig_z_z=0.025,
        sig_z_lambda=5.0e-6,
        halo_mass_observable=LognormalPowerLawHaloMassObservable(
            A_l=52.0,
            B_l=0.9,
            C_l=0.5,
            sig_A_l=0.2,
            sig_B_l=-0.05,
            sig_C_l=0.001,
        ),
    )

    print(f"init obs  :  {time.time() - t0:.4f} seconds")
    t0 = time.time()

    return (
        halo_abundance,
        area,
        halo_profile,
        halo_clustering,
        sf_counts,
        sf_profiles,
        sf_clustering,
    )


####################
# Summary Statistics
####################


def get_summ_stats(
    halo_abundance,
    area,
    halo_profile,
    halo_clustering,
    sf_counts,
    sf_profiles,
    sf_clustering,
    integ_k_arr=np.geomspace(1e-4, 10, 500),
    integ_lambda_true_arr=np.geomspace(5.0, 250.0, 51),
    integ_mass_arr=np.logspace(12.0, 16.0, 51),
    integ_ztrue_arr=np.linspace(1.0e-5, 6.0 - 1.0e-5, 200),
    halo_concentration=0.1,
):
    t0 = time.time()
    print("---------------------------")

    # Istanciate objects
    integ_ztrue_arr_new = None
    if integ_ztrue_arr is not None:
        integ_ztrue_arr_new = integ_ztrue_arr.copy()
        integ_ztrue_arr_new[0] += 1.0e-10
        integ_ztrue_arr_new[-1] -= 1.0e-10

    integ_k_arr_new = integ_k_arr.copy()
    integ_k_arr_new[0] += 1.0e-10
    integ_k_arr_new[-1] -= 1.0e-10

    modeling_counts, modeling_profiles, modeling_clustering = [
        ClusterStatisticsModeling(
            halo_abundance,
            selection_function=sf,
            integ_k_arr=integ_k_arr_new,
            integ_mass_arr=integ_mass_arr,
            integ_lambda_true_arr=integ_lambda_true_arr,
            integ_ztrue_arr=integ_ztrue_arr_new,
            area=area,
        )
        for sf in (sf_counts, sf_profiles, sf_clustering)
    ]
    cluster_counts_statistics = ClusterCounts(
        modeling_counts,
    )
    cluster_wl_statistics = ClusterWeakLensing(
        modeling_profiles,
        halo_profile,
        halo_concentration=halo_concentration,
    )
    cluster_clustering_statistics = ClusterClustering(
        modeling_clustering,
        halo_clustering,
    )

    print(f"init stat :  {time.time() - t0:.4f} seconds")

    return (
        modeling_counts,
        modeling_profiles,
        modeling_clustering,
        cluster_counts_statistics,
        cluster_wl_statistics,
        cluster_clustering_statistics,
    )


def get_values(
    modeling_counts,
    modeling_profiles,
    modeling_clustering,
    cluster_counts_statistics,
    cluster_wl_statistics,
    cluster_clustering_statistics,
    z_obs_nc_edges=np.linspace(0.2, 1.8, 9),
    lambda_obs_nc_edges=np.array([20.0, 30.0, 45.0, 60.0, 500.0]),
    z_obs_profile_edges=np.linspace(0.2, 1.8, 9),
    lambda_obs_profile_edges=np.array([20.0, 30.0, 45.0, 60.0, 500.0]),
    radius_profile_edges=np.linspace(5.0, 100.0, 11),
    lambda_obs_clustering_edges=np.array([20, 30, 500]),
    radius_clustering_edges=np.geomspace(20.0, 130.0, 31),
    zed_obs_clustering_edges=np.arange(0.2, 1.81, 0.4),
):
    t0 = time.time()
    # Compute values

    cluster_counts, counts_intermediate_integration_products = (
        cluster_counts_statistics.get_NC(
            z_obs_edges=z_obs_nc_edges,
            lambda_obs_edges=lambda_obs_nc_edges,
        )
    )
    print(f"nc        :  {time.time() - t0:.4f} seconds")
    t0 = time.time()
    cov_cluster_counts = ClusterCovariance(cluster_counts_statistics).compute(
        z_obs_edges=z_obs_nc_edges,
        lambda_obs_edges=lambda_obs_nc_edges,
        prediction=cluster_counts,
        intermediates=counts_intermediate_integration_products,
    )
    print(f"nc_cov    :  {time.time() - t0:.4f} seconds")
    t0 = time.time()
    gt_mean_values, gt_intermediate_integration_products = (
        cluster_wl_statistics.get_gt(
            z_obs_edges=z_obs_profile_edges,
            lambda_obs_edges=lambda_obs_profile_edges,
            radius_edges=radius_profile_edges,
            return_intermediate_products=True,
        )
    )
    print(f"dsig      :  {time.time() - t0:.4f} seconds")
    t0 = time.time()
    cov_gt = ClusterWeakLensingCovariance(cluster_wl_statistics).get_gt_covariance(
        z_obs_edges=z_obs_profile_edges,
        lambda_obs_edges=lambda_obs_profile_edges,
        radius_edges=radius_profile_edges,
        intermediate_integration_products=gt_intermediate_integration_products,
    )
    print(f"gt_cov    :  {time.time() - t0:.4f} seconds")
    t0 = time.time()
    cluster_clustering, clustering_intermediate_integration_products = (
        cluster_clustering_statistics.get_xi0(
            lambda_obs_edges=lambda_obs_clustering_edges,
            radius_edges=radius_clustering_edges,
            z_obs_edges=zed_obs_clustering_edges,
        )
    )
    print(f"xi        :  {time.time() - t0:.4f} seconds")
    t0 = time.time()
    cov_cluster_clustering = ClusterCovariance(cluster_clustering_statistics).compute(
        intermediates=clustering_intermediate_integration_products,
    )
    print(f"xi_cov    :  {time.time() - t0:.4f} seconds")
    return (
        cluster_counts,
        gt_mean_values,
        cluster_clustering,
        cov_cluster_counts,
        cov_cluster_clustering,
        cov_gt,
    )


def print_rel_diff(
    cluster_counts,
    gt_mean_values,
    cluster_clustering,
    cov_cluster_counts,
    cov_cluster_clustering,
    cov_gt,
):
    # Max relative difference
    print()
    print("Max relative differences to the reference values:")
    print_diff(
        "nc",
        cluster_counts,
        benchmark_values.cluster_counts,
    )
    print_diff(
        "dsig",
        gt_mean_values[0:2],
        benchmark_values.deltasigma,
    )
    print_diff(
        "xi",
        cluster_clustering[0:2],
        benchmark_values.cluster_clustering,
    )
    print_diff(
        "nc_cov",
        cov_cluster_counts[1:2],
        benchmark_values.cov_cluster_counts,
    )
    print_diff(
        "xi_cov",
        cov_cluster_clustering[1, 1, 1:3, 1:3, 10:20, 10:20],
        benchmark_values.cov_cluster_clustering,
    )
    print_diff(
        "gt_cov",
        cov_gt[1, 1, 0:2, 0:2],
        benchmark_values.cov_gt,
    )


def print_diff(name, value_test, value_ref, min_comparison_value=0):
    _msk = abs(value_ref) > min_comparison_value
    print(f"  {name:6} : {abs(value_test[_msk] / value_ref[_msk] - 1).max():.2e}")


def test_clustersummmarystatitistics():
    # benchmark values should be recoputed

    # cl_observables contains
    #   halo_abundance
    #   halo_covariance
    #   halo_profile
    #   clustering
    #   sf_counts
    #   sf_profiles
    #   sf_clustering
    cl_observables = get_observables(get_sf=get_sf_gaussian)

    t1 = time.time()

    # cl_summ_stats contains
    #   modeling_counts
    #   modeling_profiles
    #   modeling_clustering
    #   cluster_counts_statistics
    #   cluster_wl_statistics
    #   cluster_clustering_statistics
    cl_summ_stats = get_summ_stats(*cl_observables)

    # get values
    (
        cluster_counts,
        gt_mean_values,
        cluster_clustering,
        cov_cluster_counts,
        cov_cluster_clustering,
        cov_gt,
    ) = get_values(*cl_summ_stats)

    print("---------------------------")
    print(f"tot like  :  {time.time() - t1:.4f} seconds")
    print_rel_diff(
        cluster_counts,
        gt_mean_values,
        cluster_clustering,
        cov_cluster_counts,
        cov_cluster_clustering,
        cov_gt,
    )

    assert_allclose(cluster_counts, benchmark_values.cluster_counts, rtol=1e-2)

    assert_allclose(gt_mean_values[0:2], benchmark_values.deltasigma, rtol=1e-2)

    assert_allclose(cluster_clustering[0:2], benchmark_values.cluster_clustering, rtol=0.01, atol=2.0e-4,)

    assert_allclose(
        cov_cluster_counts[1:2], benchmark_values.cov_cluster_counts, rtol=5e-2
    )

    assert_allclose(
        cov_cluster_clustering[1, 1, 1:3, 1:3, 10:20, 10:20],
        benchmark_values.cov_cluster_clustering,
        rtol=5e-2,
    )

    assert_allclose(cov_gt[1, 1, 0:2, 0:2], benchmark_values.cov_gt, rtol=5e-2)


def test_clustersummmarystatitistics_interp():
    cl_observables = get_observables(get_sf=get_sf_interp)
    t1 = time.time()
    cl_summ_stats = get_summ_stats(
        *cl_observables,
        integ_lambda_true_arr=None,
        integ_ztrue_arr=None,
    )
    (
        cluster_counts,
        gt_mean_values,
        cluster_clustering,
        cov_cluster_counts,
        cov_cluster_clustering,
        cov_gt,
    ) = get_values(*cl_summ_stats)

    print("---------------------------")
    print(f"tot like  :  {time.time() - t1:.4f} seconds")
    print_rel_diff(
        cluster_counts,
        gt_mean_values,
        cluster_clustering,
        cov_cluster_counts,
        cov_cluster_clustering,
        cov_gt,
    )
    # results to be evaluated
    """
    assert_allclose(cluster_counts, benchmark_values.cluster_counts, rtol=1e-2)

    assert_allclose(gt_mean_values[0:2], benchmark_values.deltasigma, rtol=1e-2)

    assert_allclose(
        cluster_clustering[0:2], benchmark_values.cluster_clustering, rtol=1e-2
    )

    assert_allclose(
        cov_cluster_counts[1:2], benchmark_values.cov_cluster_counts, rtol=5e-2
    )

    assert_allclose(
        cov_cluster_clustering[1, 1, 1:3, 1:3, 10:20, 10:20],
        benchmark_values.cov_cluster_clustering,
        rtol=5e-2,
    )
    """


if __name__ == "__main__":
    print("Gaussian")
    cl_observables = get_observables(get_sf=get_sf_gaussian)
    t1 = time.time()
    cl_summ_stats = get_summ_stats(*cl_observables)
    cl_pred_vals = get_values(*cl_summ_stats)
    print("---------------------------")
    print(f"tot like  :  {time.time() - t1:.4f} seconds")
    print_rel_diff(*cl_pred_vals)

    print("\nInterp")
    cl_observables = get_observables(get_sf=get_sf_interp)
    t1 = time.time()
    cl_summ_stats = get_summ_stats(
        *cl_observables,
        integ_lambda_true_arr=None,
        integ_ztrue_arr=None,
    )
    cl_pred_vals = get_values(*cl_summ_stats)
    print("---------------------------")
    print(f"tot like  :  {time.time() - t1:.4f} seconds")
    print_rel_diff(*cl_pred_vals)
