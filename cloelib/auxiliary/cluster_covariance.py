"""Covariance of the galaxy cluster summary statistics.

These functions are called by cluster summary statistics methods,
which pass intermediate products to the methods implemented here.
"""

import numpy as np
from scipy.integrate import simpson
from scipy.special import eval_legendre, spherical_jn

from cloelib.auxiliary.halo_helpers import photoz_rsd_monopole_correction
from cloelib.auxiliary.lensing_covariance import ClusterWeakLensingCovariance


def _Kl_coeff(area, ell_max):
    """
    Coefficients of the spherical harmonics expansion of the angular part of the window function

    Parameters
    ----------
    area: float
        Survey area in deg^2, assumed to be a circular footprint.
    ell_max: int
       Maximum multipole at which to evaluate the coefficients

    Returns
    -------
    KL: numpy.ndarray
        Coefficients up to L multipole
    """

    ell = np.linspace(0, ell_max, ell_max + 1, dtype=int)

    theta = np.arccos(1 - (area * (np.pi / 180.0) ** 2.0) / (2 * np.pi))

    KL = (
        np.sqrt(np.pi / (2.0 * ell + 1.0))
        * (
            eval_legendre(ell - 1, np.cos(theta))
            - eval_legendre(ell + 1, np.cos(theta))
        )
        / (2.0 * np.pi * (1 - np.cos(theta)))
    )

    KL[0] = 1 / (2.0 * np.sqrt(np.pi))

    return KL


def _cov_window(iz, z_window_edges, KL, rint, background, k, z_tab_integ):
    """
    Computes the window function between redshifts bins

    Parameters
    ----------
    iz: int
        Index of the redshift bins at which to evaluate the window function
    z_window_edges: tuple
         Redshift boundaries (min, max values) of the window.
    KL: numpy.ndarray
        Spherical harmonic expansion coefficients
    rint: numpy.ndarray
        Radial window integrals (z_obs, k, ell). The row iz is filled here,
        the rows < iz must have been filled by previous calls.
    background: Background
        Background cosmology used for the comoving distances.
    k: numpy.ndarray
        Wavenumbers in h Mpc^{-1}.
    z_tab_integ: int
        Number of redshift points for the radial integration.

    Returns
    -------
    cluster count covariance window:   numpy.ndarray
            W[i,j,k] where i and j are two redshift bin and k are the wavenumbers
    """
    zarr_iz = np.linspace(z_window_edges[0], z_window_edges[1], z_tab_integ)

    rvec = background.comoving_distance(zarr_iz) * (background.H0 / 100.0)  # Mpc h^{-1}

    Vz = (rvec[-1] ** 3 - rvec[0] ** 3) / 3  # Mpc^3 h^{-3}

    kr = k[:, np.newaxis] * rvec

    rint[iz] = (
        1
        / Vz
        * simpson(
            rvec**2.0
            * np.array(
                [spherical_jn(_l, kr, derivative=False) for _l in range(len(KL))]
            ),
            x=rvec,
            axis=-1,
        ).T
    )
    return (4 * np.pi) * np.sum(
        rint[iz, :, :] * rint[: (iz + 1), :, :] * KL[:] ** 2, axis=-1
    )


def _compute_spatial_cov(
    cluster_statitstics_modeling, z_obs_edges, lambda_obs_mean, z_tab_integ, ell_max
):
    """Computes only spatial part of the covariance.

    Parameters
    ----------
    cluster_statitstics_modeling : ClusterStatisticsModeling
        Cluster summary statistics modeling object.
    z_obs_edges : numpy.ndarray
        Edges of redshift bins for the integration.
    lambda_obs_mean : numpy.ndarray
        Mean observed richness of the clusters in each redshift bin, at which the
        scatter of the observed redshift is evaluated. Dimensions: (z_obs).
    z_tab_integ : int
        Number of redshift points for the radial integration of the survey window.
    ell_max : int
        Maximum angular multipole of the survey window.

    Returns
    -------
    spatial_cov : numpy.ndarray
        Spatial part of the covariance. Dimensions: (z_obs, z_obs).
    """

    z_obs_edges_size = len(z_obs_edges) - 1
    z_mid = 0.5 * (z_obs_edges[1:] + z_obs_edges[:-1])

    # power spectrum at the center of observed redshift bins (z_obs, k)
    pk = cluster_statitstics_modeling.halo_model_properties.matter_power_spectrum_cb(
        z_mid, cluster_statitstics_modeling.tabulated_integrands["k"]
    )

    # corrected halo Pk (only 0-th order correction is enough for number counts covariance)
    # neglecting the richness dependence of the scatter within each redshift bin
    pk *= photoz_rsd_monopole_correction(
        cluster_statitstics_modeling.halo_model_properties.background,
        z_mid,
        cluster_statitstics_modeling.tabulated_integrands["k"],
        cluster_statitstics_modeling.selection_function.scatter_z_obs(
            lambda_obs_mean, z_mid
        ),
    )[0]

    # spherical harmonic expansion coefficients (covariance)
    KL = _Kl_coeff(cluster_statitstics_modeling.area, ell_max)

    # radial window integrals (z_obs, k, ell), filled bin by bin by _cov_window
    rint = np.zeros(
        (
            z_obs_edges_size,
            len(cluster_statitstics_modeling.tabulated_integrands["k"]),
            ell_max + 1,
        )
    )

    # compute spatial covariance (z_obs, z_obs)
    spatial_cov = np.zeros((z_obs_edges_size, z_obs_edges_size))
    for ind_z in range(z_obs_edges_size):
        spatial_cov[ind_z, : (ind_z + 1)] = (
            cluster_statitstics_modeling.integrate_probe_function_in_dk(
                np.sqrt(pk[ind_z] * pk[: (ind_z + 1)])
                * _cov_window(
                    ind_z,
                    (
                        z_obs_edges[ind_z],
                        z_obs_edges[ind_z + 1],
                    ),
                    KL,
                    rint,
                    cluster_statitstics_modeling.halo_model_properties.background,
                    cluster_statitstics_modeling.tabulated_integrands["k"],
                    z_tab_integ,
                ),
            )
        )
        # fill 2nd half of symmetrical matrix
        spatial_cov[: (ind_z + 1), ind_z] = spatial_cov[ind_z, : (ind_z + 1)]
    return spatial_cov


def get_NC_covariance(
    cluster_statitstics_modeling,
    z_obs_edges,
    lambda_obs_edges,
    cluster_counts,
    window_z_lambda_obs,
    z_tab_integ=31,
    ell_max=20,
):
    """Computes theoretical covariance for cluster counts, including shot noise and sample covariance

    Parameters
    ----------
    cluster_statitstics_modeling : ClusterStatisticsModeling
        Cluster summary statistics modeling object.
    z_obs_edges : numpy.ndarray
        Edges of redshift bins for the integration.
    lambda_obs_edges : numpy.ndarray
        Edges of richness bins for the integration.
    cluster_counts : numpy.ndarray
        Number counts in redshift and richness bins
    window_z_lambda_obs : numpy.ndarray
        P(lamda_obs_bin,z_obs_bin|M, ztrue).
        Dimensions: (z_obs, lambda_obs, ztrue, M) with (ztrue, M) in cluster_statitstics_modeling.tabulated_integrands.
        Computed in ClusterCounts.get_NC.

    z_tab_integ : int, optional
        Number of redshift points for the radial integration of the survey
        window. Default: 31.
    ell_max : int, optional
        Maximum angular multipole of the survey window. Default: 20.

    Returns
    -------
    cov_cluster_counts : numpy.ndarray
        Covariance number counts in redshift and richness bins,
        with shape (z_obs, z_obs, lambda_obs, lambda_obs).
    """
    z_obs_edges = np.asarray(z_obs_edges)
    lambda_obs_edges = np.asarray(lambda_obs_edges)
    cluster_counts = np.asarray(cluster_counts)
    if (
        z_obs_edges.ndim != 1
        or z_obs_edges.size < 2
        or not np.all(np.isfinite(z_obs_edges))
        or np.any(np.diff(z_obs_edges) <= 0)
    ):
        raise ValueError("Redshift edges must be finite and strictly increasing.")
    if cluster_counts.ndim != 2 or cluster_counts.shape[0] != z_obs_edges.size - 1:
        raise ValueError("Count shape does not match the redshift bins.")
    if (
        lambda_obs_edges.ndim != 1
        or cluster_counts.shape[1] != lambda_obs_edges.size - 1
    ):
        raise ValueError("Count shape does not match the richness bins.")

    ############################################
    # Get cluster statistics modeling quantities
    ############################################

    # integral of P(lambda_obs|M, z)*dn/dM*bias on lambda_obs bins and mass : (lambda_obs, ztrue)
    # cluster integrated bias : (z_obs, lambda_obs)
    halo_bias_mean_values = cluster_statitstics_modeling.integrate_probe_function_in_redshift(
        # integral of P(lambda_obs_bin,z_obs_bin|M, z)*dn/dM on lambda_obs bins and mass : (lambda_obs, ztrue)
        cluster_statitstics_modeling.integrate_probe_function_in_mass(
            cluster_statitstics_modeling.tabulated_integrands["bias(ztrue,M)"],
            window_z_lambda_obs,
        ),
    )

    ####################
    # Compute covraiance
    ####################

    # mean richness of each redshift bin, from the centers of the richness bins
    # weighted by the counts (simple average if there are no clusters) : (z_obs)
    lambda_mid = 0.5 * (lambda_obs_edges[1:] + lambda_obs_edges[:-1])
    total_counts = cluster_counts.sum(axis=1)
    lambda_obs_mean = np.divide(
        np.sum(cluster_counts * lambda_mid, axis=1),
        total_counts,
        out=np.full(total_counts.shape, lambda_mid.mean()),
        where=total_counts > 0.0,
    )

    # spatial component of covariance (z_obs, z_obs)
    spatial_cov = _compute_spatial_cov(
        cluster_statitstics_modeling, z_obs_edges, lambda_obs_mean, z_tab_integ, ell_max
    )

    # shot noise (z_obs, z_obs, lambda_obs, lambda_obs)
    _shot_noise = (
        np.diag(cluster_counts.flatten())
        .reshape(*cluster_counts.shape, *cluster_counts.shape)
        .transpose(0, 2, 1, 3)
    )

    # total covariance = shot-noise + sample covariance (z_obs, z_obs, lambda_obs, lambda_obs)
    cov_cluster_counts = _shot_noise + (
        halo_bias_mean_values[np.newaxis, :, np.newaxis, :]
        * halo_bias_mean_values[:, np.newaxis, :, np.newaxis]
        * spatial_cov[:, :, np.newaxis, np.newaxis]
    )

    return cov_cluster_counts


def get_xi_covariance(
    cluster_statitstics_modeling,
    pk_mean_values,
    radial_shell_window,
    radial_shell_volume,
    window_z_obs,
    cluster_counts,
):
    """Computes the covariance of the clustering monopole.

    Parameters
    ----------
    cluster_statitstics_modeling : ClusterStatisticsModeling
        Cluster summary statistics modeling object.
    pk_mean_values : numpy.ndarray
        Power spectrum averaged on redshift and richnesses bins (with IR-resummation).
        Computed in ClusterClustering.get_xi0.
    radial_shell_window : numpy.ndarray
        Cluster count covariance window (z_obs, lambda_obs, k),
        with (k) in cluster_statitstics_modeling.tabulated_integrands.
        Computed in ClusterClustering.get_xi0.
    radial_shell_volume : numpy.ndarray
        Spherical shell volume (z_obs, radius).
        Computed in ClusterClustering.get_xi0.
    window_z_obs : numpy.ndarray
        Integral of P(z_obs|lambda_obs, ztrue) in z_obs bins.
        Dimensions: (z_obs, lambda_obs, ztrue) with (ztrue) in cluster_statitstics_modeling.tabulated_integrands.
        Computed in ClusterClustering.get_xi0.
    cluster_counts : numpy.ndarray
        Number counts in redshift and richness bins

    Returns
    -------
    cov_cluster_clustering : numpy.ndarray
        Covariance of the two point correlation function in richness, redshift and radial bins
    """
    z_obs_edges_size, lambda_obs_edges_size = cluster_counts.shape
    _, radius_edges_size = radial_shell_volume.shape

    ########################################
    # Cluster statistics modeling quantities
    ########################################

    # Compute observed volume in each redshift bin : (z_obs, lambda_obs)
    volume_mean_values = (
        cluster_statitstics_modeling.integrate_probe_function_in_redshift(window_z_obs)
    )
    # Compute output shot-noise terms : (z_obs, lambda_obs, lambda_obs)
    vol_over_cluster_counts = (
        volume_mean_values[:, :, np.newaxis]
        / cluster_counts[:, :, np.newaxis]
        * np.identity(lambda_obs_edges_size)[np.newaxis, :, :]
    )

    #############################
    # Compute nuisance parameters
    #############################

    #    alpha(ztrue,lambda_obs), beta(ztrue,lambda_obs),
    #    gamma(ztrue,lambda_obs) are nuisance parameters to be fitted on
    #    (few, ~100) simulations to correct for bias model inaccuracy,
    #    non-poissonian shot-noise and high-order terms ref values are
    #    alpha=0, beta=1, gamma=0 (see Euclid Collaboration : Fumagalli et
    #    al. 2022)
    alpha = np.zeros((z_obs_edges_size, lambda_obs_edges_size))
    beta = np.ones((z_obs_edges_size, lambda_obs_edges_size))
    gamma = np.zeros((z_obs_edges_size, lambda_obs_edges_size))

    # Combine alpha, beta with pk, vol and reshape to be used
    # in cov_g, cov_ng integral
    # shape (z_obs_edges, lambda_obs, lambda_obs, k)
    beta_pk_mean_values = (
        beta[:, :, np.newaxis, np.newaxis]
        * beta[:, np.newaxis, :, np.newaxis]
        * pk_mean_values
    )
    # shape (z_obs_edges, lambda_obs, lambda_obs, k)
    avol_bpk_mean_values = (
        # reshape alpha to be (z_obs, lambda_obs, lambda_obs)
        (1 + alpha)[:, :, np.newaxis, np.newaxis]
        * (1 + alpha)[:, np.newaxis, :, np.newaxis]
        * vol_over_cluster_counts[:, :, :, np.newaxis]
        + beta_pk_mean_values
    )

    ####################
    # Compute covariance
    ####################

    # define cluster clustering bin numbers for loops
    lambda_bin_loop = range(lambda_obs_edges_size)
    rad_bin_loop = range(radius_edges_size)

    # cov_g, cov_ng are TWO TERMS OF EQ. 73
    _cov_gaussian = np.zeros(
        (
            z_obs_edges_size,
            lambda_obs_edges_size,
            lambda_obs_edges_size,
            lambda_obs_edges_size,
            lambda_obs_edges_size,
            radius_edges_size,
            radius_edges_size,
        )
    )
    _cov_nongaussian = np.zeros(
        (
            z_obs_edges_size,
            lambda_obs_edges_size,
            lambda_obs_edges_size,
            lambda_obs_edges_size,
            lambda_obs_edges_size,
            radius_edges_size,
            radius_edges_size,
        )
    )

    # note : this could be reduced to compute only half of the matrix
    for ind_lambda_i in lambda_bin_loop:
        for ind_lambda_j in lambda_bin_loop:
            for ind_radius in rad_bin_loop:
                _cov_nongaussian[
                    :,
                    ind_lambda_i,
                    ind_lambda_j,
                    ind_lambda_i,
                    ind_lambda_j,
                    ind_radius,
                    ind_radius,
                ] = (
                    cluster_statitstics_modeling.integrate_probe_function_in_dk(
                        radial_shell_window[:, ind_radius, :]
                        * beta_pk_mean_values[:, ind_lambda_i, ind_lambda_j, :],
                    )
                    * (1 + gamma[:, ind_lambda_i])
                    * vol_over_cluster_counts[:, ind_lambda_i, ind_lambda_i]
                    * (1 + gamma[:, ind_lambda_j])
                    * vol_over_cluster_counts[:, ind_lambda_j, ind_lambda_j]
                    / radial_shell_volume[:, ind_radius]
                )

            for ind_lambda_k in lambda_bin_loop:
                for ind_lambda_h in lambda_bin_loop:
                    # somehow using integrate_probe_function_in_k is much faster then
                    # integrate_probe_function_in_dk here, to be investigated

                    # gaussian term
                    _cov_gaussian[
                        :,
                        ind_lambda_i,
                        ind_lambda_j,
                        ind_lambda_k,
                        ind_lambda_h,
                        :,
                        :,
                    ] = cluster_statitstics_modeling.integrate_probe_function_in_k(
                        radial_shell_window[:, np.newaxis, :, :]
                        * radial_shell_window[:, :, np.newaxis, :]
                        * avol_bpk_mean_values[
                            :, ind_lambda_i, ind_lambda_k, np.newaxis, np.newaxis, :
                        ]
                        * avol_bpk_mean_values[
                            :, ind_lambda_j, ind_lambda_h, np.newaxis, np.newaxis, :
                        ]
                        * cluster_statitstics_modeling.tabulated_integrands["dk"],
                    )

    # Compute the covariance : (z_obs, lambda_obs,  lambda_obs, lambda_obs, lambda_obs, radius, radius)
    # for tranposing lambda_obs_clustering bins
    _invert_index = (0, 1, 2, 4, 3, 5, 6)
    _cov_clustering_4_lambda_obs_edges = (
        (_cov_gaussian + _cov_nongaussian)
        + (_cov_gaussian + _cov_nongaussian).transpose(_invert_index)
    ) / volume_mean_values[
        :, :, np.newaxis, np.newaxis, np.newaxis, np.newaxis, np.newaxis
    ]

    # cov_xi(lambda_obs_i, lambda_obs_j, lambda_obs_k, lambda_obs_l) =
    # cov_xi(lambda_obs_j, lambda_obs_i, lambda_obs_l, lambda_obs_k)
    # so reshape and keep only two of them
    triangle_indexes = np.triu_indices(lambda_obs_edges_size)
    # simplify first pair
    _cov_clustering_3_lambda_obs_edges = _cov_clustering_4_lambda_obs_edges[
        :, triangle_indexes[0], triangle_indexes[1], :, :, :, :
    ]
    # simplify second pair
    _cov_clustering_2_lambda_obs_edges = _cov_clustering_3_lambda_obs_edges[
        :, :, triangle_indexes[0], triangle_indexes[1], :, :
    ]

    ### EQ. 89 + RESHAPE according to 2ptCF ###
    # Current covariance is shape (z_obs, lambda_obs, lambda_obs, radius, radius),
    # make it (z_obs, z_obs, lambda_obs, lambda_obs, radius, radius),
    # being diagonal in (z_obs, z_obs)
    cov_cluster_clustering = (
        np.identity(z_obs_edges_size)[
            :, :, np.newaxis, np.newaxis, np.newaxis, np.newaxis
        ]
        * _cov_clustering_2_lambda_obs_edges
    )
    return cov_cluster_clustering


def get_gt_covariance(
    cluster_weak_lensing,
    z_obs_edges,
    lambda_obs_edges,
    radius_edges,
    intermediate_integration_products=None,
    covariance_settings=None,
):
    """Computes the Gaussian covariance of the reduced shear profile
    (shape noise, LSS and intrinsic terms, Wu et al. 2019).

    Parameters
    ----------
    cluster_weak_lensing : ClusterWeakLensing
        Cluster weak lensing object, with the source redshift distribution set
        in its profile.
    z_obs_edges : numpy.ndarray
        Edges of redshift bins for the integration.
    lambda_obs_edges : numpy.ndarray
        Edges of richness bins for the integration.
    radius_edges : numpy.ndarray
        Edges of radial bins for the profile (units: physical Mpc/h).
    intermediate_integration_products : dict, None
        Window function, number density and cluster counts computed in
        ClusterWeakLensing.get_gt with the same redshift and richness bins.
        If None, they are recomputed.
    covariance_settings : dict, None
        Keyword arguments of `ClusterWeakLensingCovariance` (e.g. n_eff,
        sigma_e, nonlinear_perturbations, source_selection). If None, its
        defaults are used.

    Returns
    -------
    cov_gt : numpy.ndarray
        Covariance of the reduced shear, diagonal in redshift bins,
        with shape (z_obs, z_obs, lambda_obs, lambda_obs, radius, radius).
    """
    return ClusterWeakLensingCovariance(
        cluster_weak_lensing,
        **({} if covariance_settings is None else covariance_settings),
    ).get_gt_covariance(
        z_obs_edges,
        lambda_obs_edges,
        radius_edges,
        intermediate_integration_products=intermediate_integration_products,
    )
