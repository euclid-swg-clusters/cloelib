"""

## Notes :

- Cluster counts

"""

# General imports
import numpy as np

# cloelib imports
from cloelib.auxiliary.cluster_covariance import get_NC_covariance
from cloelib.summary_statistics.clusters.statistics_modeling import (
    ClusterStatisticsModeling,
)

# import jax


class ClusterCounts:
    """Object to compute cluster counts"""

    def __init__(
        self,
        cluster_statitstics_modeling: ClusterStatisticsModeling,
        z_tab_integ: int = 31,
        ell_max: int = 20,
    ):
        """
        Initializes the cluster counts

        Parameters
        ----------
        cluster_statitstics_modeling : ClusterStatisticsModeling
            Cluster summary statistics modeling object, it contains functions
            for cluster statistics and tabled values for integration.
        z_tab_integ : int, optional
            Number of redshift points for the radial integration of the survey
            window, used in the covariance. Default: 31.
        ell_max : int, optional
            Maximum angular multipole of the survey window, used in the
            covariance. Default: 20.
        """
        if not isinstance(z_tab_integ, (int, np.integer)) or z_tab_integ < 2:
            raise ValueError("z_tab_integ must be an integer >= 2.")
        if not isinstance(ell_max, (int, np.integer)) or ell_max < 0:
            raise ValueError("ell_max must be a nonnegative integer.")

        # cluster counts summary statistics, contains tables for integrals
        # and functions to compute binned integrals of counts
        self.cluster_statitstics_modeling = cluster_statitstics_modeling

        # survey window settings for the covariance
        self.z_tab_integ = z_tab_integ
        self.ell_max = ell_max

    def get_NC(
        self,
        z_obs_edges,
        lambda_obs_edges,
        return_covariance=False,
    ):
        """Computes the cluster counts and, if requested, their covariance.

        Parameters
        ----------
        z_obs_edges : numpy.ndarray
            Edges of redshift bins for the integration.
        lambda_obs_edges : numpy.ndarray
            Edges of richness bins for the integration.
        return_covariance : bool, optional
            If true, also returns the covariance of the cluster counts
            (shot noise and sample covariance). Default: False.

        Returns
        -------
        cluster_counts : numpy.ndarray
            Number counts in redshift and richness bins
        cov_cluster_counts : numpy.ndarray, optional
            Covariance of the number counts, with shape
            (z_obs, z_obs, lambda_obs, lambda_obs).
            Returned only when `return_covariance` is true.

        Examples
        --------
        >>> counts = cluster_counts.get_NC(z_obs_edges, lambda_obs_edges)
        >>> counts, cov = cluster_counts.get_NC(
        ...     z_obs_edges, lambda_obs_edges, return_covariance=True
        ... )
        """

        ############################################
        # Get cluster statistics modeling quantities
        ############################################
        # P(lambda_obs_bin,z_obs_bin|M, z): (z_obs_bin,lambda_obs_bin, ztrue, mass)
        window_redshift_lambda_obs = (
            self.cluster_statitstics_modeling.window_redshift_richness_observed(
                z_obs_edges, lambda_obs_edges
            )
        )
        # cluster counts : (z_obs, lambda_obs)
        cluster_counts = self.cluster_statitstics_modeling.integrate_probe_function_in_redshift(
            # integral of P(lambda_obs_bin,z_obs_bin|M, z)*dn/dM on lambda_obs bins and mass : (lambda_obs, ztrue)
            self.cluster_statitstics_modeling.integrate_probe_function_in_mass(
                np.ones((1, 1)), window_redshift_lambda_obs
            ),
        )

        if not return_covariance:
            return cluster_counts

        cov_cluster_counts = get_NC_covariance(
            self.cluster_statitstics_modeling,
            z_obs_edges,
            lambda_obs_edges,
            cluster_counts,
            window_redshift_lambda_obs,
            z_tab_integ=self.z_tab_integ,
            ell_max=self.ell_max,
        )
        return cluster_counts, cov_cluster_counts
