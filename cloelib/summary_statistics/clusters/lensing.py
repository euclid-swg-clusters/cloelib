"""

## Notes :

- Cluster profile lensing

"""

# General imports
import numpy as np

from cloelib.observables.halos.halo_abundance import CastroHaloAbundance

# cloelib imports
from cloelib.auxiliary.cluster_covariance import get_gt_covariance
from cloelib.observables.halos.halo_profile import HaloProfile
from cloelib.summary_statistics.clusters.statistics_modeling import (
    ClusterStatisticsModeling,
)

# import jax


class ClusterWeakLensing:
    def __init__(
        self,
        cluster_statitstics_modeling: ClusterStatisticsModeling,
        profile: HaloProfile,
        halo_concentration: float,
        covariance_settings: dict | None = None,
    ):
        """
        Initializes the cluster profile lensing

        Parameters
        ----------
        cluster_statitstics_modeling : ClusterStatisticsModeling
            Cluster summary statistics modeling object, it contains functions
            for cluster statistics and tabled values for integration.
        profile : Profile
            Halo weak lensing radial profile object
        halo_concentration : float
            Halo concentration
        covariance_settings : dict, None
            Keyword arguments of `ClusterWeakLensingCovariance` (e.g. n_eff,
            sigma_e, nonlinear_perturbations, source_selection), used by
            `get_gt` with ``return_covariance=True``. If None, its defaults are
            used.
        """
        halo_abundance = cluster_statitstics_modeling.halo_abundance
        Delta_abundance = halo_abundance.overdensity_type
        Delta_profile = profile.overdensity_type
        if isinstance(halo_abundance, CastroHaloAbundance) and Delta_profile != "vir":
            raise ValueError(
                f"If the Castro HMF is used, only virial overdensities can be considered. "
                f"The current overdensity in the profile modeling is {Delta_profile}."
            )
        if Delta_abundance != Delta_profile:
            raise ValueError(
                f"The overdensity definition of the mass profile ({Delta_profile}) differs "
                f"from the one adopted for halo abundance modeling ({Delta_abundance}).)"
            )

        # cluster counts summary statistics, contains tables for integrals
        # and functions to compute binned integrals of counts
        self.cluster_statitstics_modeling = cluster_statitstics_modeling

        # observable objects
        self.profile = profile

        # internal values
        self.halo_concentration = halo_concentration

        # settings of the reduced shear covariance
        self.covariance_settings = (
            {} if covariance_settings is None else dict(covariance_settings)
        )

    def _get_profile(
        self,
        z_obs_edges,
        lambda_obs_edges,
        radius_edges,
        effective_inverse_critical_surface_mass_density=None,
        return_covariance=False,
        optical_selection_correction=None,
    ):
        """Compute weak lensing profile, it can be excess surface density or reduced shear.

        Parameters
        ----------
        z_obs_edges : numpy.ndarray
            Edges of redshift bins for the integration.
        lambda_obs_edges : numpy.ndarray
            Edges of richness bins for the integration.
        radius_edges : numpy.ndarray
            Edges of radial bins for the profile, computed at the center of the bins.
        effective_inverse_critical_surface_mass_density : numpy.array, None
            The effective inverse of the critical surface density.
            If provided, it must be shape (ztrue, M, radius) and this function
            returns the reduced shear, else it returns the excess surface density.
        return_covariance : bool, optional
            If true, also returns the covariance of the reduced shear, computed
            by `get_gt_covariance` with `covariance_settings`. Implemented only
            for the reduced shear. Default: False.
        optical_selection_correction : numpy.ndarray, None
            Multiplicative optical selection bias correction of the profile,
            with shape broadcastable to (z_obs, lambda_obs, radius). If not
            None, it is applied to the returned profile and to the intrinsic
            term of the covariance (see `get_gt_covariance`).

        Returns
        -------
        wl_profile_mean_values : numpy.ndarray
            Weak lensing quantity (excess surface density or reduced shear) in redshift,
            richness, and radial bins.
        cov_gt : numpy.ndarray, optional
            Covariance of the reduced shear, with shape
            (z_obs, z_obs, lambda_obs, lambda_obs, radius, radius).
            Returned only when `return_covariance` is true.
        """
        if (
            return_covariance
            and effective_inverse_critical_surface_mass_density is None
        ):
            raise ValueError(
                "The covariance is implemented only for the reduced shear (get_gt)."
            )
        ############################################
        # Get cluster statistics modeling quantities
        ############################################
        # P(lambda_obs_bin,z_obs_bin|M, z): (z_obs_bin,lambda_obs_bin, ztrue, mass)
        window_redshift_lambda_obs = (
            self.cluster_statitstics_modeling.window_redshift_richness_observed(
                z_obs_edges, lambda_obs_edges
            )
        )
        # integral of P(lambda_obs_bin,z_obs_bin|M, z)*dn/dM over mass : (z_obs, lambda_obs, ztrue)
        number_density = (
            self.cluster_statitstics_modeling.integrate_probe_function_in_mass(
                np.ones((1, 1)), window_redshift_lambda_obs
            )
        )
        # cluster counts : (z_obs, lambda_obs)
        cluster_counts = (
            self.cluster_statitstics_modeling.integrate_probe_function_in_redshift(
                number_density
            )
        )

        ########################
        # Compute binned profile
        ########################

        # mass/richness part

        # excess surface mass density at the center of the radial bins : (ztrue, M, radius)
        # the halo bias is used only if the profile includes the 2-halo term
        excess_surface_mass_density = self.profile.excess_surface_mass_density(
            0.5 * (radius_edges[:-1] + radius_edges[1:]),
            self.cluster_statitstics_modeling.tabulated_integrands["ztrue"],
            self.cluster_statitstics_modeling.tabulated_integrands["M"],
            self.halo_concentration,
            halo_bias=self.cluster_statitstics_modeling.tabulated_integrands[
                "bias(ztrue,M)"
            ],
        )
        # excess surface mass density in a richness bin, integrated on mass w HMF
        # Dimension: (z_obs_bin, lambda_obs_bin, ztrue, radius)
        excess_surface_density_in_window_lambda_obs_mass_integrated = (
            self.cluster_statitstics_modeling.integrate_probe_function_in_mass(
                excess_surface_mass_density,
                window_redshift_lambda_obs[:, :, :, :, np.newaxis],
            )
        )

        # redshift part

        # Apply effective inverse critical surface mass density if provided
        if effective_inverse_critical_surface_mass_density is not None:
            excess_surface_density_in_window_lambda_obs_mass_integrated *= (
                effective_inverse_critical_surface_mass_density[
                    :, np.newaxis, :, np.newaxis
                ]
            )

        # output : (z_obs, lambda_obs, radius)
        wl_profile_mean_values = (
            self.cluster_statitstics_modeling.integrate_probe_function_in_redshift(
                excess_surface_density_in_window_lambda_obs_mass_integrated,
            )
        ) / cluster_counts[:, :, np.newaxis]
        if optical_selection_correction is not None:
            wl_profile_mean_values = (
                wl_profile_mean_values * optical_selection_correction
            )
        if not return_covariance:
            return wl_profile_mean_values

        cov_gt = get_gt_covariance(
            self,
            z_obs_edges,
            lambda_obs_edges,
            radius_edges,
            window_redshift_lambda_obs,
            number_density,
            cluster_counts,
            optical_selection_correction=optical_selection_correction,
            covariance_settings=self.covariance_settings,
        )
        return wl_profile_mean_values, cov_gt

    def get_DeltaSigma(
        self, z_obs_edges, lambda_obs_edges, radius_edges, return_covariance=False
    ):
        """Compute excess surface density profile.

        Parameters
        ----------
        z_obs_edges : numpy.ndarray
            Edges of redshift bins for the integration.
        lambda_obs_edges : numpy.ndarray
            Edges of richness bins for the integration.
        radius_edges : numpy.ndarray
            Edges of radial bins for the profile, computed at the center of the bins.
        return_covariance : bool, optional
            Present for consistency with `get_gt`. The covariance is
            implemented only for the reduced shear, so True raises a
            NotImplementedError. Default: False.

        Returns
        -------
        deltasigma_mean_values : numpy.ndarray
            Excess surface density in redshift, richness, and radial bins.
        """
        if return_covariance:
            raise NotImplementedError(
                "The covariance is implemented only for the reduced shear (get_gt)."
            )
        # output : (z_obs, lambda_obs, radius)
        return self._get_profile(
            z_obs_edges,
            lambda_obs_edges,
            radius_edges,
            effective_inverse_critical_surface_mass_density=None,
        )

    def get_gt(
        self,
        z_obs_edges,
        lambda_obs_edges,
        radius_edges,
        opt_sel_bias_params=None,
        return_covariance=False,
    ):
        """Compute reduced shear profile.

        Parameters
        ----------
        z_obs_edges : numpy.ndarray
            Edges of redshift bins for the integration.
        lambda_obs_edges : numpy.ndarray
            Edges of richness bins for the integration.
        radius_edges : numpy.ndarray
            Edges of radial bins for the profile, computed at the center of the bins.
        opt_sel_bias_params: tuple, None
            If not None, applies the optical selection bias correction to the
            profile multiplying it by
            ``self.optical_selection_bias_correction(radius_mean, *opt_sel_bias_params)``,
            with ``radius_mean`` the centers of the radial bins.
            The values must be ``opt_sel_bias_params=(R0, A, alpha, beta, gamma)``,
            where each individual parameter must be either float or have shape
            (redshift, richness) bins.
        return_covariance : bool, optional
            If true, also returns the Gaussian covariance of the reduced shear
            (shape noise, LSS and intrinsic terms, Wu et al. 2019), computed by
            `get_gt_covariance` with `covariance_settings`. The radii
            are physical Mpc/h. Default: False.

        Returns
        -------
        gt_mean_values : numpy.ndarray
           Reduced shear in redshift, richness, and radial bins.
        cov_gt : numpy.ndarray, optional
            Covariance of the reduced shear, diagonal in redshift bins, with shape
            (z_obs, z_obs, lambda_obs, lambda_obs, radius, radius). With
            `opt_sel_bias_params`, the optical selection bias correction is
            applied also to its intrinsic term (see `get_gt_covariance`).
            Returned only when `return_covariance` is true.

        Examples
        --------
        >>> gt = cluster_wl.get_gt(z_obs_edges, lambda_obs_edges, radius_edges)
        >>> gt, cov = cluster_wl.get_gt(
        ...     z_obs_edges, lambda_obs_edges, radius_edges, return_covariance=True
        ... )
        """
        z_obs_edges_size = len(z_obs_edges) - 1

        # Effective inverse critical surface mass density : (z_obs, ztrue)
        # the sources are selected at the true redshift of the clusters
        effective_inverse_critical_surface_mass_density = np.tile(
            self.profile.sigma_crit_inv_eff(
                self.cluster_statitstics_modeling.tabulated_integrands["ztrue"]
            ),
            (z_obs_edges_size, 1),
        )

        opt_sel_corr = None
        if opt_sel_bias_params is not None:
            # correction at the center of the radial bins : (z_obs, lambda_obs, radius)
            opt_sel_corr = self.optical_selection_bias_correction(
                0.5 * (radius_edges[:-1] + radius_edges[1:]),
                *(np.asarray(par)[..., np.newaxis] for par in opt_sel_bias_params),
            )
        # output : (z_obs, lambda_obs, radius), and covariance if requested
        return self._get_profile(
            z_obs_edges,
            lambda_obs_edges,
            radius_edges,
            effective_inverse_critical_surface_mass_density,
            return_covariance=return_covariance,
            optical_selection_correction=opt_sel_corr,
        )

    @staticmethod
    def optical_selection_bias_correction(R, R0, A, alpha, beta, gamma):
        r"""
        Correction for the weak lensing optical selection bias to account for
        miscentering and projection effects. To be multiplied directly to the WL
        profile integrated in observed richness and redshift. Effect measured in
        Ingrao et al. 2026 (https://doi.org/10.48550/arXiv.2605.02723):

        ..math:
            B(R) = A \left(\frac{R}{R_0}\right)^{\alpha}
            \left[1 + \left(\frac{R}{R_0}\right)^{\gamma}\right]^{\frac{\beta - \alpha}{\gamma}} + 1

        so that the correction scales as :math:`R^\alpha` at small radii and as
        :math:`R^\beta` at large radii.

        Parameters
        ----------
        R: numpy.ndarray
            Radius of the profile in Mpc/h
        R0: float, numpy.ndarray
            Transition scale in Mpc/h
        A: float, numpy.ndarray
            Amplitude of the correction
        alpha: float, numpy.ndarray
            Slope at small radii
        beta: float, numpy.ndarray
            Slope at large radii
        gamma: float, numpy.ndarray
            Smoothness of the transition between slopes

        All parameters must be broadcastable with R.

        Returns
        -------
        numpy.ndarray
            Correction for WL optical selection bias, with the broadcast shape of
            the inputs.
        """
        # Note:
        # Reasonable values for the parameters are: R0=1.20cMpc/h, A=0.20, alpha=4.0,
        # beta=−0.3 , gamma=1.6
        x = R / R0
        return A * x**alpha * (1 + x**gamma) ** ((beta - alpha) / gamma) + 1
