"""

## Notes :

- Cluster statistics modeling

"""

# General imports
import numpy as np
from scipy.integrate import simpson

# cloelib imports
from cloelib.cosmology import derived_cosmology
from cloelib.observables.halos.halo_abundance import HaloAbundance
from cloelib.observables.halos.selection_function import SelectionFunction

# import jax


class ClusterStatisticsModeling:
    """Object to compute cluster statistics modeling

    Attributes
    ----------
    tabulated_integrands : dict
        Dictionary with tables that will be used for integrations. Contains :

            * k (numpy.ndarray) : Values of k to be used in integrations
            * M (numpy.ndarray) : Values of mass to be used in integrations
            * lambda_true (numpy.ndarray) : Values of true richness to be used in integrations
            * ztrue (numpy.ndarray) : Values of true redshift to be used in integrations
            * dv/dz(ztrue) (numpy.ndarray) : Values for volume element at each redshift
            * dn/dM(ztrue,M) (numpy.ndarray) : Values for the halo mass function dn/dmdz
            * bias(ztrue,M) (numpy.ndarray) : Values for the halo bias halo_bias
            * dk (numpy.ndarray) : Kernel k^2/2*pi^2 to be used in k integrations
    """

    def __init__(
        self,
        halo_abundance: HaloAbundance,
        selection_function: SelectionFunction,
        integ_k_arr: np.ndarray,
        integ_mass_arr: np.ndarray,
        integ_lambda_true_arr: np.ndarray | None = None,
        integ_ztrue_arr: np.ndarray | None = None,
        area: float = 10313,
    ):
        """
        Initialize the cluster statistics

        Parameters
        ----------
        HaloAbundance : HaloAbundance
            Halo mass function and bias object
        selection_function : SelectionFunction
            Selection function object
        integ_k_arr : numpy.ndarray
            Values of k to be used in integrations, stored in tabulated_integrands
        integ_mass_arr : numpy.ndarray
            Values of mass to be used in integrations, stored in tabulated_integrands
        integ_lambda_true_arr : numpy.ndarray
            Values of true richness to be used in integrations, stored in tabulated_integrands.
            Should be None when a NumericalSelectionFunction is passed as the internal
            lambda_true stored in NumericalSelectionFunction will be used.
        integ_ztrue_arr : numpy.ndarray
            Values of true redshift to be used in integrations, stored in tabulated_integrands.
            Should be None when a NumericalSelectionFunction is passed as the internal
            lambda_true stored in NumericalSelectionFunction will be used.
        area : float
            Effective area of the survey in deg2.
        """
        # observable objects
        self.area = area
        self.halo_abundance = halo_abundance
        self.selection_function = selection_function

        # check the consistency between the selection function and the integration arrays
        self._numerical_sf = hasattr(selection_function, "_sel_cl_data")
        if self._numerical_sf:
            if any(arr is not None for arr in (integ_lambda_true_arr, integ_ztrue_arr)):
                raise ValueError(
                    "integ_lambda_true_arr and integ_ztrue_arr should be None"
                    " when type(selection_function) == NumericalSelectionFunction."
                )
            integ_lambda_true_arr = selection_function.lambda_true
            integ_ztrue_arr = selection_function.z_true
        elif any(arr is None for arr in (integ_lambda_true_arr, integ_ztrue_arr)):
            raise ValueError(
                "integ_lambda_true_arr and integ_ztrue_arr should be provided"
                " when type(selection_function) != NumericalSelectionFunction."
            )

        # check if the integration points lie within the interpolation ranges
        if self.halo_model_properties.interpolate_pk:
            z_knots, k_knots = self.halo_model_properties.Pk_interp_cb.get_knots()
            if (
                integ_ztrue_arr.min() <= z_knots.min()
                or integ_ztrue_arr.max() >= z_knots.max()
            ):
                raise ValueError(
                    "integ_ztrue_arr points lie outside the P(k,z) interpolation range."
                )
            if integ_k_arr.min() <= k_knots.min() or integ_k_arr.max() >= k_knots.max():
                raise ValueError(
                    "integ_k_arr points lie outside the P(k,z) interpolation range."
                )

        if self.halo_model_properties.interpolate_da:
            z_knots = self.halo_model_properties.da_interp.get_knots()
            if (
                integ_ztrue_arr.min() <= z_knots.min()
                or integ_ztrue_arr.max() >= z_knots.max()
            ):
                raise ValueError(
                    "integ_ztrue_arr points lie outside the D_A interpolation range."
                )

        # integration tables
        self.tabulated_integrands = {
            "k": integ_k_arr,  # k array
            "M": integ_mass_arr,  # mass array in Msun h^-1
            "lambda_true": integ_lambda_true_arr,  # true richness array
            "ztrue": integ_ztrue_arr,  # true redshift array
            # volume element at each point of z array
            "dv/dz(ztrue)": derived_cosmology.dV_dzdO(
                self.halo_model_properties.perturbations.background,
                integ_ztrue_arr,
                hubble_units=True,
            )
            * self.area
            * (np.pi**2.0 / 180.0**2.0),
            # hmf at the center of observed redshift bins
            "dn/dM(ztrue,M)": self.halo_abundance.dn_dm(
                integ_ztrue_arr, integ_mass_arr
            ),
            # halo bias at the center of observed redshift bins
            # only work for virial overdensity
            "bias(ztrue,M)": self.halo_abundance.bias(integ_ztrue_arr, integ_mass_arr),
            # kernel for integration in k
            "dk": integ_k_arr**2.0 / (2.0 * np.pi**2),
        }

    @property
    def halo_model_properties(self):
        return self.halo_abundance.halo_model_properties

    # ----------------------------
    # cluster statistics functions
    # ----------------------------

    def window_z_observed(self, z_obs_edges, lambda_obs_edges):
        r"""Compute the window function of each observed redshift bin, given by:

        ..math:
            W_{\Delta z_{\rm obs}}(\lambda_{\rm obs}, z_{\rm true}) = \int_{\Delta z_{\rm obs}}dz_{\rm obs} P(z_{\rm obs}|\lambda_{\rm obs}, z_{\rm true})

        Parameters
        ---------
        z_obs_edges : numpy.ndarray
            Edges of redshift bins for the integration.
        lambda_obs_edges : numpy.ndarray
            Edges of richness bins for the integration.

        Returns
        -------
        window_z_obs : numpy.ndarray
            Integral of P(z_obs|lambda_obs, ztrue) in z_obs bins,
            where (ztrue) are the values in self.tabulated_integrands.
            Dimensions: (z_obs_edges, lambda_obs_edges, ztrue).
        """
        kwargs = {
            "z_obs_edges": z_obs_edges,
            "lambda_obs_edges": lambda_obs_edges,
            "z_true": self.tabulated_integrands["ztrue"],
            "lambda_true": self.tabulated_integrands["lambda_true"],
        }
        if self._numerical_sf:
            kwargs.pop("z_true")
            kwargs.pop("lambda_true")
        return self.selection_function.window_z_observed(**kwargs)

    def window_richness_observed(self, lambda_obs_edges):
        r"""Compute the window function of each observed richness bin, given by:

        ..math:
            W_{\Delta\lambda_{\rm obs}}(M, z_{\rm true}) = \int_{\Delta\lambda_{\rm obs}}d\lambda_{\rm obs} P(\lambda_{\rm obs}|M, z_{\rm true})

        Parameters
        ----------
        lambda_obs_edges : numpy.ndarray
            Edges of richness bins for the integration.

        Returns
        -------
        window_lambda_obs : numpy.ndarray
            Integral of P(lambda_obs|M, ztrue) in lambda_obs bins,
            where (M, ztrue) are the values in self.tabulated_integrands.
            Dimensions: (lambda_obs_edges, ztrue, M).
        """
        kwargs = {
            "lambda_obs_edges": lambda_obs_edges,
            "mass": self.tabulated_integrands["M"],
            "z_true": self.tabulated_integrands["ztrue"],
            "lambda_true": self.tabulated_integrands["lambda_true"],
        }
        if self._numerical_sf:
            kwargs.pop("z_true")
            kwargs.pop("lambda_true")
        return self.selection_function.window_richness_observed(**kwargs)

    def window_redshift_richness_observed(self, z_obs_edges, lambda_obs_edges):
        r"""Compute the window function of each observed richness and redshift bin, given by:

        ..math:
            W_{\Delta\lambda_{\rm obs},\Delta\z_{\rm obs}}(M, z_{\rm true}) =
            \int_{\Delta z_{\rm obs}}dz_{\rm obs}
            \int_{\Delta\lambda_{\rm obs}}d\lambda_{\rm obs}
            P(\lambda_{\rm obs}, z_{\rm obs}|M, z_{\rm true})

        Parameters
        ----------
        z_obs_edges : numpy.ndarray
            Edges of redshift bins for the integration.
        lambda_obs_edges : numpy.ndarray
            Edges of richness bins for the integration.

        Returns
        -------
        numpy.ndarray
            Window function for observed redshift and richness bins.
            Dimensions: (z_obs_bins, lambda_obs_bins, z_true, mass).
        """
        kwargs = {
            "z_obs_edges": z_obs_edges,
            "lambda_obs_edges": lambda_obs_edges,
            "mass": self.tabulated_integrands["M"],
            "z_true": self.tabulated_integrands["ztrue"],
            "lambda_true": self.tabulated_integrands["lambda_true"],
        }
        if self._numerical_sf:
            kwargs.pop("z_true")
            kwargs.pop("lambda_true")
        return self.selection_function.window_redshift_richness_observed(**kwargs)

    # ---------------------
    # integration functions
    # ---------------------

    def integrate_probe_function_in_k(self, kernel):
        """Integrate the kernel in k.

        Parameters
        ----------
        kernel : numpy.ndarray
            Quantity to be integrated in k space. Can be multidimensional, but
            the last dimension must be of size (k) from self.tabulated_integrands.

        Returns
        -------
        integrated_kernel : numpy.ndarray
            Quantity integrated in k, dimension same as input
            minus the last one.


        Note
        ----
            This exist as a function on its own for the cluster clustering covariange
            computation, somehow it is faster than using integrate_probe_function_in_k_space,
            to be investigated.
        """
        return simpson(kernel, x=self.tabulated_integrands["k"])

    def integrate_probe_function_in_dk(self, kernel):
        """Integrate the kernel in k space with a k^2/2pi kernel.

        Parameters
        ----------
        kernel : numpy.ndarray
            Quantity to be integrated in k space. Can be multidimensional, but
            the last dimension must be of size (k) from self.tabulated_integrands.

        Returns
        -------
        integrated_kernel : numpy.ndarray
            Quantity integrated in k space, dimension same as input
            minus the last one.
        """
        return self.integrate_probe_function_in_k(
            kernel * self.tabulated_integrands["dk"]
        )

    def integrate_probe_function_in_mass(
        self, probe_function, window_redshift_lambda_obs
    ):
        """Integrate over mass convolving with the halo mass function.

        Parameters
        ----------
        probe_function : numpy.ndarray
            Kernel to be integrated in mass and convoluted with observed richness bins.
            Must be dimension (ztrue, M, ...) with (ztrue, M) from self.tabulated_integrands.
        window_redshift_richness_obs : numpy.ndarray
            Window function for observed redshift and richness bins,
            W(lambda_true,z_true|lambda_ob_bin_i,z_ob_bin_j),
            convolved with P(lambda_true|M,ztrue),
            where (M, ztrue) are the values in self.tabulated_integrands.
            Dimensions: (z_obs_bins, lambda_obs_bins, z_true, mass)

        Returns
        -------
        integrated_probe_function : numpy.ndarray
            Quantity integrated in mass with the halo mass function and convoluted
            with observed richness bins. Dimension (z_obs_bins, lambda_obs_bins, z_true),
            with (ztrue) from self.tabulated_integrands.
        """
        # Add lambda_obs_edges dimension to probe_function
        _probe_function = probe_function[np.newaxis, np.newaxis, ...]

        # reshape HMF to make it same shape as probe_function
        extra_axes = tuple(range(4, 4 + len(_probe_function.shape[4:])))
        _hmf = np.expand_dims(
            self.tabulated_integrands["dn/dM(ztrue,M)"], axis=(0, 1, *extra_axes)
        )
        # integral of P(lambda_obs_bin_i,z_ob_bin_j|M, z)*dn/dM(M,z) over mass
        # Dimension: (z_obs_bins, lambda_obs_bins, z_true)
        integrated_probe_function = simpson(
            _probe_function * _hmf * window_redshift_lambda_obs,
            x=self.tabulated_integrands["M"],
            axis=3,
        )
        return integrated_probe_function

    def integrate_probe_function_in_redshift(self, probe_function):
        """Integrate in true volume dv/dz(ztrue) a probe_function that has been
        binned in observed richness, in each observed redsfhit bin.

        Parameters
        ----------
        probe_function : numpy.ndarray
            Kernel binned in observed richness to be integrated in true redshift, and
            convoluted with observed redshift bins. Must be dimension
            (z_obs, lambda_obs, ztrue, ...) with (ztrue) from self.tabulated_integrands.

        Returns
        -------
        integrated_probe_function : numpy.ndarray
            Quantity integrated in true redshift for each observed bin.
            Dimension (z_obs, lambda_obs, ...).
        """

        # reshape dvdz to be the same shape as probe_function
        extra_axes = tuple(range(3, 3 + len(probe_function.shape[3:])))
        _dvdz = np.expand_dims(
            self.tabulated_integrands["dv/dz(ztrue)"], axis=(0, 1, *extra_axes)
        )

        # output : (z_obs, lambda_obs_edges)
        integrated_probe_function = simpson(
            probe_function * _dvdz,
            x=self.tabulated_integrands["ztrue"],
            axis=2,
        )
        return integrated_probe_function
