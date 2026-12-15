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
        miscentered_profile: HaloProfile | None = None,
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
        miscentered_profile : Profile, None
            Profile of the miscentered clusters (``MiscenteredHaloProfile``,
            numerical, or ``EmulatorMiscenteredHaloProfile``), whose surface mass density
            methods take the miscentering scale ``sigma_off`` after the
            concentration. Required to use ``miscentering_params`` in
            `get_DeltaSigma` and `get_gt`.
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
        if (
            miscentered_profile is not None
            and miscentered_profile.overdensity_type != Delta_profile
        ):
            raise ValueError(
                "The overdensity definition of the miscentered profile "
                f"({miscentered_profile.overdensity_type}) differs from the one of the "
                f"centered profile ({Delta_profile})."
            )

        # cluster counts summary statistics, contains tables for integrals
        # and functions to compute binned integrals of counts
        self.cluster_statitstics_modeling = cluster_statitstics_modeling

        # observable objects
        self.profile = profile
        self.miscentered_profile = miscentered_profile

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
        miscentering_params=None,
        effective_inverse_critical_surface_mass_density_2=None,
    ):
        r"""Compute weak lensing profile, it can be excess surface density or reduced shear.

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
            by `get_gt_covariance` with `covariance_settings` and
            `miscentering_params`. Implemented only for the reduced shear.
            Default: False.
        optical_selection_correction : numpy.ndarray, None
            Multiplicative optical selection bias correction of the profile,
            with shape broadcastable to (z_obs, lambda_obs, radius). If not
            None, it is applied to the returned profile and to the intrinsic
            term of the covariance (see `get_gt_covariance`).
        miscentering_params : tuple, None
            If None, all the clusters are centered. Otherwise ``(f_cen, sigma_off)``:
            a fraction ``f_cen`` of the clusters is centered and the rest is
            miscentered with a Rayleigh distribution of the offsets of scale
            ``sigma_off`` (physical Mpc/h), modeled with ``miscentered_profile``.
            Or a mixture of populations ``((f_1, sigma_off_1), (f_2, sigma_off_2), ...)``
            with fractions summing to 1, where ``sigma_off_i = None`` is a
            centered population. Each population includes the 2-halo term if its
            profile does.
        effective_inverse_critical_surface_mass_density_2 : numpy.array, None
            The effective inverse of the squared critical surface density
            <Sigma_crit^-2>, with the same shape as
            ``effective_inverse_critical_surface_mass_density``. If provided, the
            reduced shear of each halo is computed as (Seitz & Schneider 1997)

            .. math::
                g_t = \frac{\langle\Sigma_{\rm cr}^{-1}\rangle\Delta\Sigma}
                {1 - \langle\Sigma_{\rm cr}^{-2}\rangle /
                \langle\Sigma_{\rm cr}^{-1}\rangle\,\Sigma}

            separately for each population of clusters, before the integration
            in mass and redshift. Otherwise, the tangential shear (weak-shear
            limit) is returned.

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
        reduced_shear = effective_inverse_critical_surface_mass_density_2 is not None
        if reduced_shear and effective_inverse_critical_surface_mass_density is None:
            raise ValueError(
                "The reduced shear requires both <Sigma_crit^-1> and <Sigma_crit^-2>."
            )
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

        # (fraction, profile, extra arguments of the profile) of each population
        if miscentering_params is None:
            populations = [(1.0, self.profile, ())]
        else:
            if self.miscentered_profile is None:
                raise ValueError(
                    "miscentering_params requires a miscentered_profile in "
                    "ClusterWeakLensing."
                )
            populations = [
                (fraction, self.profile, ())
                if sigma_off is None
                else (fraction, self.miscentered_profile, (sigma_off,))
                for fraction, sigma_off in self._miscentering_mixture(
                    miscentering_params
                )
                if fraction > 0.0
            ]

        # excess surface mass density at the center of the radial bins (and surface
        # mass density for the reduced shear) of each population : (ztrue, M, radius)
        # the halo bias is used only if the profile includes the 2-halo term
        profile_args = (
            0.5 * (radius_edges[:-1] + radius_edges[1:]),
            self.cluster_statitstics_modeling.tabulated_integrands["ztrue"],
            self.cluster_statitstics_modeling.tabulated_integrands["M"],
            self.halo_concentration,
        )
        halo_bias = self.cluster_statitstics_modeling.tabulated_integrands[
            "bias(ztrue,M)"
        ]
        population_profiles = [
            (
                fraction,
                profile.excess_surface_mass_density(
                    *profile_args, *extra, halo_bias=halo_bias
                ),
                profile.surface_mass_density(*profile_args, *extra, halo_bias=halo_bias)
                if reduced_shear
                else None,
            )
            for fraction, profile, extra in populations
        ]

        if not reduced_shear:
            # excess surface mass density in a richness bin, integrated on mass w HMF
            # Dimension: (z_obs_bin, lambda_obs_bin, ztrue, radius)
            excess_surface_density_in_window_lambda_obs_mass_integrated = self.cluster_statitstics_modeling.integrate_probe_function_in_mass(
                sum(
                    fraction * excess_surface_mass_density
                    for fraction, excess_surface_mass_density, _ in population_profiles
                ),
                window_redshift_lambda_obs[:, :, :, :, np.newaxis],
            )

            # redshift part

            # Apply effective inverse critical surface mass density if provided
            if effective_inverse_critical_surface_mass_density is not None:
                excess_surface_density_in_window_lambda_obs_mass_integrated *= (
                    effective_inverse_critical_surface_mass_density[
                        :, np.newaxis, :, np.newaxis
                    ]
                )
        else:
            # the reduced shear of each halo depends on the sources of the z_obs bin,
            # so the mass integral is done for each z_obs bin
            excess_surface_density_in_window_lambda_obs_mass_integrated = []
            for ind_z in range(window_redshift_lambda_obs.shape[0]):
                sig_crit_inv = effective_inverse_critical_surface_mass_density[ind_z]
                # <Sigma_crit^-2>/<Sigma_crit^-1>, 0 where there are no sources
                sig_crit_inv_ratio = np.divide(
                    effective_inverse_critical_surface_mass_density_2[ind_z],
                    sig_crit_inv,
                    out=np.zeros_like(sig_crit_inv),
                    where=sig_crit_inv > 0.0,
                )[:, np.newaxis, np.newaxis]
                # reduced shear, weighted sum of the populations : (ztrue, M, radius)
                reduced_shear_profile = sum(
                    fraction
                    * sig_crit_inv[:, np.newaxis, np.newaxis]
                    * excess_surface_mass_density
                    / (1.0 - sig_crit_inv_ratio * surface_mass_density)
                    for fraction, excess_surface_mass_density, surface_mass_density in (
                        population_profiles
                    )
                )
                excess_surface_density_in_window_lambda_obs_mass_integrated.append(
                    self.cluster_statitstics_modeling.integrate_probe_function_in_mass(
                        reduced_shear_profile,
                        window_redshift_lambda_obs[
                            ind_z : ind_z + 1, :, :, :, np.newaxis
                        ],
                    )
                )
            excess_surface_density_in_window_lambda_obs_mass_integrated = (
                np.concatenate(
                    excess_surface_density_in_window_lambda_obs_mass_integrated, axis=0
                )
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
            miscentering_params=miscentering_params,
        )
        return wl_profile_mean_values, cov_gt

    @staticmethod
    def _miscentering_mixture(miscentering_params):
        r"""
        Fractions and miscentering scales of the cluster populations.

        Parameters
        ----------
        miscentering_params : tuple
            ``(f_cen, sigma_off)``, or ``((f_1, sigma_off_1), (f_2, sigma_off_2), ...)``,
            see `_get_profile`.

        Returns
        -------
        mixture : list
            ``[(f_1, sigma_off_1), ...]``, with ``sigma_off_i = None`` for a
            centered population.
        """
        if np.ndim(miscentering_params[0]) == 0:
            f_cen, sigma_off = miscentering_params
            if not 0.0 <= f_cen <= 1.0:
                raise ValueError(f"f_cen (={f_cen}) must be between 0 and 1.")
            return [(f_cen, None), (1.0 - f_cen, sigma_off)]
        mixture = [(fraction, sigma_off) for fraction, sigma_off in miscentering_params]
        fractions = np.array([fraction for fraction, _ in mixture])
        if np.any(fractions < 0.0) or not np.isclose(fractions.sum(), 1.0, atol=1.0e-6):
            raise ValueError(
                f"The fractions of the miscentering populations ({fractions}) must be "
                "non-negative and sum to 1."
            )
        return mixture

    def get_DeltaSigma(
        self,
        z_obs_edges,
        lambda_obs_edges,
        radius_edges,
        miscentering_params=None,
        return_covariance=False,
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
        miscentering_params : tuple, None
            Fraction of centered clusters and scale of the miscentering
            ``(f_cen, sigma_off)``, or mixture of populations
            ``((f_1, sigma_off_1), ...)`` (see `_get_profile`). Requires a
            ``miscentered_profile``. If None, all the clusters are centered.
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
            miscentering_params=miscentering_params,
        )

    def get_gt(
        self,
        z_obs_edges,
        lambda_obs_edges,
        radius_edges,
        opt_sel_bias_params=None,
        return_covariance=False,
        miscentering_params=None,
        reduced_shear=True,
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
            The values must be
            ``opt_sel_bias_params=(R0, A, alpha, beta, gamma, offset)``,
            where each individual parameter must be either float or have shape
            (redshift, richness) bins.
        return_covariance : bool, optional
            If true, also returns the Gaussian covariance of the reduced shear
            (shape noise, LSS and intrinsic terms, Wu et al. 2019), computed by
            `get_gt_covariance` with `covariance_settings`. The radii
            are physical Mpc/h. Default: False.
        miscentering_params : tuple, None
            Fraction of centered clusters and scale of the miscentering
            ``(f_cen, sigma_off)``, or mixture of populations
            ``((f_1, sigma_off_1), ...)`` (see `_get_profile`). Requires a
            ``miscentered_profile``. If None, all the clusters are centered.
        reduced_shear : bool, optional
            If true (default), returns the reduced shear g_t = gamma_t / (1 - kappa),
            computed for each halo with the first two moments of the inverse
            critical surface density over the sources (see `_get_profile`).
            Otherwise, returns the tangential shear gamma_t (weak-shear limit).
            The covariance is the one of gamma_t in both cases.

        Returns
        -------
        gt_mean_values : numpy.ndarray
           Reduced (or tangential) shear in redshift, richness, and radial bins.
        cov_gt : numpy.ndarray, optional
            Covariance of the reduced shear, diagonal in redshift bins, with shape
            (z_obs, z_obs, lambda_obs, lambda_obs, radius, radius). With
            `opt_sel_bias_params`, the optical selection bias correction is
            applied also to its intrinsic term (see `get_gt_covariance`), as
            the miscentering with `miscentering_params`.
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
        # <Sigma_crit^-2> for the reduced shear : (z_obs, ztrue)
        effective_inverse_critical_surface_mass_density_2 = (
            np.tile(
                self.profile.sigma_crit_inv_eff(
                    self.cluster_statitstics_modeling.tabulated_integrands["ztrue"],
                    power=2,
                ),
                (z_obs_edges_size, 1),
            )
            if reduced_shear
            else None
        )

        opt_sel_corr = None
        if opt_sel_bias_params is not None:
            if len(opt_sel_bias_params) != 6:
                raise ValueError(
                    "opt_sel_bias_params must be (R0, A, alpha, beta, gamma, offset)."
                )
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
            miscentering_params=miscentering_params,
            effective_inverse_critical_surface_mass_density_2=(
                effective_inverse_critical_surface_mass_density_2
            ),
        )

    @staticmethod
    def optical_selection_bias_correction(R, R0, A, alpha, beta, gamma, offset):
        r"""
        Correction for the weak lensing optical selection bias to account for
        miscentering and projection effects. To be multiplied directly to the WL
        profile integrated in observed richness and redshift. Effect measured in
        Ingrao et al. 2026 (https://doi.org/10.48550/arXiv.2605.02723):

        ..math:
            B(R) = A \left(\frac{R}{R_0}\right)^{\alpha}
            \left[1 + \left(\frac{R}{R_0}\right)^{\gamma}\right]^{\frac{\beta - \alpha}{\gamma}}
            + \mathrm{offset}

        so that the deviation from the offset scales as :math:`R^\alpha` at small
        radii and as :math:`R^\beta` at large radii.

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
        offset: float, numpy.ndarray
            Value of the correction at small radii (1 for no correction there).
            A value different from 1 rescales the 1-halo term too.

        All parameters must be broadcastable with R.

        Returns
        -------
        numpy.ndarray
            Correction for WL optical selection bias, with the broadcast shape of
            the inputs.
        """
        # Note:
        # Reasonable values for the parameters are: R0=1.20cMpc/h, A=0.20, alpha=4.0,
        # beta=−0.3 , gamma=1.6, offset=1.0
        x = R / R0
        return A * x**alpha * (1 + x**gamma) ** ((beta - alpha) / gamma) + offset
