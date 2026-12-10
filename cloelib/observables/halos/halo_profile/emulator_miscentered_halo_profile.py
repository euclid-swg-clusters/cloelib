import os
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import i0e
from scipy.stats import rayleigh

from cloelib.auxiliary.cluster_emulators import ClusterEmuNet, get_emulator_data
from cloelib.auxiliary.halo_helpers import convert_distance
from cloelib.observables.halos.halo_model_properties import HaloModelProperties

from .halo_profile_base import HaloProfileBase
from .bmo_halo_profile import BMOHaloProfile
from .nfw_halo_profile import NFWHaloProfile


class EmulatorMiscenteredHaloProfile(HaloProfileBase):
    r"""
    Miscentered halo profile evaluated via neural-network emulators.

    Two independent six-hidden-layer networks (one for :math:`\Sigma_\mathrm{off}`,
    one for :math:`\Delta\Sigma_\mathrm{off}`) replace the numerical integration
    of the azimuthally averaged miscentered profiles. Each emulator predicts

    .. math::

        \ln\!\left(\frac{\Sigma_\mathrm{off}(R)}{\rho_s}\right)
        \quad\text{or}\quad
        \ln\!\left(\frac{\Delta\Sigma_\mathrm{off}(R)}{\rho_s}\right)

    as a function of the four input features
    :math:`[\log_{10} R,\, \log_{10} R_\mathrm{vir},\, c,\, \sigma_\mathrm{off}]`.

    Parameters
    ----------
    halo_model_properties : HaloModelProperties
        HaloModelProperties object carrying the cosmology.
    overdensity_type : str, optional
        Overdensity type passed to :class:`HaloProfileCore`.  Default ``"vir"``.
    overdensity : int, optional
        Overdensity value passed to :class:`HaloProfileCore`.  Default ``200``.
    two_halo : str, optional
        If ``"sum"``, the 1-halo and miscentered 2-halo profile are summed.
        If ``"max"``, the maximum between them is considered at each point.
        If ``"None"``, the 2-halo is not included. Default is ``"None"``.
    two_halo_miscentering : str, optional
        Form of the miscentered 2-halo term: ``"exact"`` (convolution of the
        centered 2-halo profile with the Rice kernel of the offsets, see
        `surface_mass_density_2h_off`) or ``"semiapprox"`` (see
        `surface_mass_density_2h_off_semiapprox`). Default ``"exact"``.
        The semi-approximated excess surface density is biased at
        R < a few sigma_off (see `_miscentered_2h_semiapprox`), but the
        resulting reduced shear profile, dominated by the 1-halo term there, is
        accurate to ~0.2% (linear P(k)) and ~2% (nonlinear P(k)) for
        sigma_off = 0.2 Mpc/h.
    roff_grid_size : int, optional
        Number of grid points of the integration over the miscentering offset
        in the semi-approximated miscentered 2-halo term. Default ``50``.
    misc_2h_R_min : float, optional
        Minimum radius (Mpc/h) of the logarithmic grid of the exact miscentered
        2-halo term. Default ``1e-3``.
    misc_2h_dlnR : float, optional
        Logarithmic spacing of the grid of the exact miscentered 2-halo term.
        Default ``0.02``.
    misc_2h_n_sigma : float, optional
        In the exact miscentered 2-halo term, the centered profile is used for
        R > misc_2h_n_sigma * sigma_off, where the miscentering correction is of
        order (sigma_off / R)^2, and the Rice kernel is truncated 8 sigma_off
        beyond it. Default ``25``.

    Notes
    -----
    The default case used in the implementation as for the BMO halo profile,
    with the emulater trained setting tau_vir = 3.0 within these boundaries
    # Bounds #log10R [pMpc/h] # log10 Rvir [pMpc/h] # c # sigma_off [pMpc/h]
    lower_bounds = [-4., np.log10(0.15), 0.5, 0.05]
    upper_bounds = [np.log10(30.), np.log10(2.2), 10., 0.8]

    These emulators were trained following Eq. 8 of
    `Johnston et al. 2007 <https://arxiv.org/pdf/0709.1159.pdf>`_ for the
    miscentering PDF and the BMO truncated NFW profile of
    `Baltz et al. 2009 <https://ui.adsabs.harvard.edu/abs/2009JCAP...01..015B/abstract>`_.

    Also these Emulators were trained with the ln of the profile, an exp operation
    has to be applied to recover the profiles.
    """

    def __init__(
        self,
        halo_model_properties: HaloModelProperties,
        overdensity_type: str = "vir",
        overdensity: int = 200,
        two_halo: str = "None",
        two_halo_miscentering: str = "exact",
        roff_grid_size: int = 50,
        misc_2h_R_min: float = 1.0e-3,
        misc_2h_dlnR: float = 0.02,
        misc_2h_n_sigma: float = 25.0,
    ):
        HaloProfileBase.__init__(
            self,
            halo_model_properties,
            overdensity_type=overdensity_type,
            overdensity=overdensity,
        )
        if two_halo_miscentering not in ("exact", "semiapprox"):
            raise ValueError(
                "two_halo_miscentering must be 'exact' or 'semiapprox', "
                f"got {two_halo_miscentering}."
            )
        self.two_halo = two_halo
        self.two_halo_miscentering = two_halo_miscentering
        self.roff_grid_size = roff_grid_size
        self.misc_2h_R_min = misc_2h_R_min
        self.misc_2h_dlnR = misc_2h_dlnR
        self.misc_2h_n_sigma = misc_2h_n_sigma
        # Rice kernels of the exact miscentered 2-halo term
        self._rice_cache = {}

        self._trunc_fact = None
        self._emu_sigma = None
        self._emu_delta_sigma = None

    def set_weights(
        self,
        sigma_weights: dict | str | None = None,
        delta_sigma_weights: dict | str | None = None,
    ):
        r"""
        Instantiate and load the two emulator networks from weight dicts,
        falling back to the weights embedded in EmuNetWeights

        Parameters
        ----------
        sigma_weights : dict, str, optional
            Weight dictionary for the :math:`\Sigma_\mathrm{off}` emulator,
            or npz file containing the dictionary. The dictionary must have the
            keys ``fc1_w`` … ``fc6_w``, ``fc1_b`` … ``fc6_b``,
            ``params_min`` (array_like, shape (4,), minima used to normalise the inputs),
            ``params_max`` (array_like, shape (4,), maxima used to normalise the inputs),
            ``profile_model`` (must be ``BMO`` or ``NFW``),
            and ``trunc_fact`` (float, truncation radius in units of the overdensity radius,
            only required if ``profile_model=BMO``).
            Defaults to the weights in `zenodo <https://zenodo.org/records/21380106/files/NN_6hidLwoBN_5e5trainNOSTDwRlg01_bs32_lr1e4red_hs512_3000e_MSELoss_Sigma_1h_off_4parms.npz>`_.
        delta_sigma_weights : dict, str, optional
            Weight dictionary for the :math:`\Delta\Sigma_\mathrm{off}`
            emulator or npz file containing the dictionary. Same keys as ``sigma_weights``.
            Defaults to the weights in `zenodo <https://zenodo.org/records/21380106/files/NN_6hidLwithoutBN_5e5trainNOSTDwRlg01noRescale_bs32_lr1e4red_hs512_3000e_MSELoss_DSigma_1h_off_4parms.npz>`_.
        hidden_size : int, optional
            Hidden-layer width of the emulator networks. Default ``512``.
        """
        # get default data

        zenodo_url = "https://zenodo.org/records/21380106/files"
        datapath = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "emulator_data"
        )

        if sigma_weights is None:
            sigma_weights = "NN_6hidLwoBN_5e5trainNOSTDwRlg01_bs32_lr1e4red_hs512_3000e_MSELoss_Sigma_1h_off_4parms.npz"
        if isinstance(sigma_weights, str):
            sigma_weights = get_emulator_data(
                sigma_weights, filepath=datapath, zenodo_url=zenodo_url
            )

        if delta_sigma_weights is None:
            delta_sigma_weights = "NN_6hidLwithoutBN_5e5trainNOSTDwRlg01noRescale_bs32_lr1e4red_hs512_3000e_MSELoss_DSigma_1h_off_4parms.npz"
        if isinstance(delta_sigma_weights, str):
            delta_sigma_weights = get_emulator_data(
                delta_sigma_weights, filepath=datapath, zenodo_url=zenodo_url
            )

        # set up profile

        if (
            sigma_weights["profile_model"].lower()
            != delta_sigma_weights["profile_model"].lower()
        ):
            raise ValueError(
                "Pofile models in sigma_weights and delta_sigma_weights are different!"
            )

        if sigma_weights["profile_model"].lower() == "nfw":
            self._rho_s = NFWHaloProfile._rho_s
        elif sigma_weights["profile_model"].lower() == "bmo":
            if sigma_weights["trunc_fact"] != delta_sigma_weights["trunc_fact"]:
                raise ValueError(
                    "trunc_fact in sigma_weights and delta_sigma_weights are different!"
                )
            self._trunc_fact = sigma_weights["trunc_fact"]
            # tau = R_t / R_s = trunc_fact * c
            self._rho_s = lambda Delta, c: BMOHaloProfile._rho_s(
                Delta, c, tau=self._trunc_fact * c
            )
        else:
            raise ValueError("Pofile model in sigma_weights must be NFW or BMO")

        # set up emulators

        self._emu_sigma = ClusterEmuNet(**sigma_weights["header"])
        self._emu_sigma.load_from_dict(sigma_weights)

        self._emu_delta_sigma = ClusterEmuNet(**delta_sigma_weights["header"])
        self._emu_delta_sigma.load_from_dict(delta_sigma_weights)

    def _emulator_profile(
        self,
        emu: ClusterEmuNet,
        R_mpc: np.ndarray,
        R_vir: np.ndarray,
        densityThreshold: np.ndarray,
        c: float,
        sigma_off: float,
    ) -> np.ndarray:
        r"""
        Run one emulator over the full (z, M, R) grid.

        Parameters
        ----------
        emu : ClusterEmuNet
            The emulator network to evaluate.
        R_mpc : np.ndarray
            Projected radii (Mpc/h), shape ``(1, 1, R.size)``.
        R_vir : np.ndarray
            Virial radii (Mpc/h), shape ``(z.size, M.size, 1)``.
        densityThreshold: np.ndarray
            Threshold density (units : h * Msun / Mpc**2)  with shape (z.size, 1, 1)
        c : float
            Concentration.
        sigma_off : float
            Miscentering scatter (Mpc/h).

        Returns
        -------
        profile : np.ndarray
            Predicted profile (h Msun/pc²), shape ``(z.size, M.size, R.size)``.
        """
        # Broadcast each quantity to (Nz, NM, NR)
        out_shape = np.broadcast_shapes(R_mpc.shape, R_vir.shape)
        n_points = int(np.prod(out_shape))
        inputs = np.column_stack(
            [
                np.broadcast_to(np.log10(R_mpc), out_shape).flatten(),
                np.broadcast_to(np.log10(R_vir), out_shape).flatten(),
                np.full(n_points, c),
                np.full(n_points, sigma_off),
            ]
        )  # (Nz*NM*NR, 4)

        # Run emulator (Nz*NM*NR), undo log-scaling and multiply by rho_s
        profile = np.exp(emu.forward(inputs)).reshape(out_shape) * self._rho_s(
            densityThreshold, c
        )  # Msun h² / Mpc³ · Mpc

        # Convert to h Msun / pc²: 1 Mpc = 1e6 pc  →  1/Mpc² = 1e-12 /pc²
        return profile * 1.0e-12

    def surface_mass_density(
        self,
        R: np.ndarray,
        z: np.ndarray,
        M: np.ndarray,
        c: float,
        sigma_off: float,
        halo_bias: np.ndarray | None = None,
        radius_units: str = "Mpc/h",
    ) -> np.ndarray:
        r"""
        Miscentered surface mass density profile :math:`\Sigma_\mathrm{off}`.

        Parameters
        ----------
        R : np.ndarray
            Projected radii (units controlled by ``radius_units``).
        z : np.ndarray
            Lens redshifts, shape ``(Nz,)``.
        M : np.ndarray
            Halo masses (Msun / h), shape ``(NM,)``.
        c : float
            Concentration.
        sigma_off : float
            Scatter of the Rayleigh miscentering PDF (Mpc/h),
            see Eq. 8 of `Johnston et al. 2007
            <https://arxiv.org/pdf/0709.1159.pdf>`_.
            It is also used for the miscentered 2-halo term.
        halo_bias : np.ndarray, optional
            Halo bias used for the 2h term, with shape ``(Nz, NM)``. Required
            if ``two_halo`` is not ``"None"``.
        radius_units : str, optional
            Unit for the input radii.  Accepted values are
            ``"Mpc/h"``, ``"radians"``, ``"degrees"``, ``"arcmin"``,
            ``"arcsec"``.  Default ``"Mpc/h"``.

        Returns
        -------
        Sigma_off : np.ndarray
            Miscentered surface mass density (h Msun / pc²),
            shape ``(Nz, NM, NR)``.
        """
        if self._emu_sigma is None:
            raise ValueError("Emulator not set up. Run set_weights first")
        Sigma_off = self._emulator_profile(
            self._emu_sigma,
            *self.surface_mass_density_args(R, z, M, radius_units=radius_units),
            c=c,
            sigma_off=sigma_off,
        )
        if self.two_halo != "None":
            # miscentered 2-halo term, with the same miscentering distribution

            def func_2h(R, z, radius_units):
                return self._surface_mass_density_2h_off(R, z, sigma_off, radius_units)

            Sigma_off = self._include_2h_term(
                self.two_halo,
                Sigma_off,
                func_2h=func_2h,
                R=R,
                z=z,
                halo_bias=halo_bias,
                radius_units=radius_units,
            )

        self.check_profile_shape(R, z, M, Sigma_off)

        return Sigma_off

    def excess_surface_mass_density(
        self,
        R: np.ndarray,
        z: np.ndarray,
        M: np.ndarray,
        c: float,
        sigma_off: float,
        halo_bias: np.ndarray | None = None,
        radius_units: str = "Mpc/h",
    ) -> np.ndarray:
        r"""
        Miscentered excess surface mass density profile
        :math:`\Delta\Sigma_\mathrm{off}`.

        Parameters
        ----------
        R : np.ndarray
            Projected radii (units controlled by ``radius_units``).
        z : np.ndarray
            Lens redshifts, shape ``(Nz,)``.
        M : np.ndarray
            Halo masses (Msun / h), shape ``(NM,)``.
        c : float
            Concentration.
        sigma_off : float
            Scatter of the Rayleigh miscentering PDF (Mpc/h),
            see Eq. 8 of `Johnston et al. 2007
            <https://arxiv.org/pdf/0709.1159.pdf>`_.
            It is also used for the miscentered 2-halo term.
        halo_bias : np.ndarray, optional
            Halo bias used for the 2h term, with shape ``(Nz, NM)``. Required
            if ``two_halo`` is not ``"None"``.
        radius_units : str, optional
            Unit for the input radii.  Accepted values are
            ``"Mpc/h"``, ``"radians"``, ``"degrees"``, ``"arcmin"``,
            ``"arcsec"``.  Default ``"Mpc/h"``.

        Returns
        -------
        DeltaSigma_off : np.ndarray
            Miscentered excess surface mass density (h Msun / pc²),
            shape ``(Nz, NM, NR)``.
        """
        if self._emu_delta_sigma is None:
            raise ValueError("Emulator not set up. Run set_weights first")
        DeltaSigma_off = self._emulator_profile(
            self._emu_delta_sigma,
            *self.surface_mass_density_args(R, z, M, radius_units=radius_units),
            c=c,
            sigma_off=sigma_off,
        )
        if self.two_halo != "None":
            # miscentered 2-halo term, with the same miscentering distribution

            def func_2h(R, z, radius_units):
                return self._excess_surface_mass_density_2h_off(
                    R, z, sigma_off, radius_units
                )

            DeltaSigma_off = self._include_2h_term(
                self.two_halo,
                DeltaSigma_off,
                func_2h=func_2h,
                R=R,
                z=z,
                halo_bias=halo_bias,
                radius_units=radius_units,
            )

        self.check_profile_shape(R, z, M, DeltaSigma_off)

        return DeltaSigma_off

    def _surface_mass_density_2h_off(self, R, z, sigma_off, radius_units):
        r"""Miscentered 2-halo surface density in the form `two_halo_miscentering`."""
        if self.two_halo_miscentering == "exact":
            return self.surface_mass_density_2h_off(
                R, z, sigma_off, radius_units=radius_units
            )
        return self.surface_mass_density_2h_off_semiapprox(
            R, z, sigma_off, radius_units=radius_units
        )

    def _excess_surface_mass_density_2h_off(self, R, z, sigma_off, radius_units):
        r"""Miscentered 2-halo excess surface density in the form `two_halo_miscentering`."""
        if self.two_halo_miscentering == "exact":
            return self.excess_surface_mass_density_2h_off(
                R, z, sigma_off, radius_units=radius_units
            )
        return self.excess_surface_mass_density_2h_off_semiapprox(
            R, z, sigma_off, radius_units=radius_units
        )

    def _miscentered_2h_conv(
        self,
        R,
        z,
        sigma_off,
        excess=False,
        radius_units="Mpc/h",
    ):
        r"""
        Miscentered 2-halo term from the exact average over the offsets.

        For a Rayleigh distribution of the offsets with scale `sigma_off`
        (2D Gaussian offset), the azimuthally averaged surface density around the
        offset centre is the convolution of the centered profile with the Rice
        distribution of the distance from the true centre:

        .. math::

            \Sigma_{\rm off}(R) = \int_0^\infty dR'\, \frac{R'}{\sigma_{\rm off}^2}
            e^{-(R^2 + R'^2)/2\sigma_{\rm off}^2}\, I_0\left(\frac{R R'}
            {\sigma_{\rm off}^2}\right) \Sigma_{\rm 2h}(R')

        The centered 2-halo surface density is computed once on a logarithmic grid
        and the kernel is applied with a matrix product. The excess surface density
        is :math:`\Delta\Sigma_{\rm off}(R) = \bar\Sigma_{\rm off}(<R) -
        \Sigma_{\rm off}(R)`, i.e. the tangential shear around the offset centre.
        For :math:`R > n_{\sigma}\,\sigma_{\rm off}`, with :math:`n_{\sigma}` =
        `misc_2h_n_sigma` (default 25), the miscentering correction is of order
        :math:`(\sigma_{\rm off}/R)^2` (below 0.2% at the default) and the centered
        profile is used. For the smaller radii the kernel is truncated at
        :math:`R' < (n_{\sigma} + 8)\,\sigma_{\rm off}`, where its Gaussian factor
        is below :math:`e^{-32}`. The other grid settings are given in the
        constructor (`misc_2h_R_min`, `misc_2h_dlnR`).

        Parameters
        ----------
        R: np.ndarray
            Radial points (units : Mpc / h)
        z: np.ndarray
            Redshift.
        sigma_off: float
            Scale of the Rayleigh miscentering distribution (units : Mpc / h).
        excess: bool, optional
            If True, return the excess surface density, otherwise the surface density.
        radius_units: str
            Unit for the input radius. Accepted values are:
            "Mpc/h", "radians", "degrees", "arcmin", "arcsec".

        Returns
        -------
        profile: np.ndarray
            Miscentered 2-halo surface or excess surface density profile
            (units : h * Msun / pc**2). Shape: (z.size, R.size).
        """
        z = np.atleast_1d(z)
        R_min, dlnR = self.misc_2h_R_min, self.misc_2h_dlnR

        # radius in Mpc/h with shape (z.size, R.size)
        if radius_units.lower() != "mpc/h":
            D_A = (
                self.halo_model_properties.angular_diameter_distance(z)
                * self.background.h
            )  # Mpc / h
            R_mpc = convert_distance(R, radius_units, "Mpc/h", D_A[:, np.newaxis])
        else:
            R_mpc = np.broadcast_to(np.atleast_1d(R), (z.size, np.size(R)))

        # integration grid and centered 2-halo surface density, shape (z.size, N)
        R_id = self.misc_2h_n_sigma * sigma_off
        R_max = max(R_mpc.max(), R_id + 8.0 * sigma_off)
        R_grid = np.exp(np.arange(np.log(R_min), np.log(R_max) + dlnR, dlnR))
        Sigma = self.halo_model_properties.surface_mass_density_2h(R_grid, z, "Mpc/h")

        n_ker, inner, kernel = self._cached_rice_kernel(R_grid, sigma_off, R_id, dlnR)

        Sigma_off = Sigma.copy()
        Sigma_off[:, :n_ker][:, inner] = Sigma[:, :n_ker] @ kernel.T

        if excess:
            # mean surface density within R (constant profile below R_min)
            cumulative = (
                cumulative_trapezoid(
                    Sigma_off * R_grid**2.0, np.log(R_grid), axis=1, initial=0.0
                )
                + 0.5 * Sigma_off[:, :1] * R_min**2.0
            )
            profile_grid = 2.0 * cumulative / R_grid**2.0 - Sigma_off
        else:
            profile_grid = Sigma_off

        return np.array(
            [
                np.interp(np.log(R_mpc[i]), np.log(R_grid), profile_grid[i])
                for i in range(z.size)
            ]
        )

    def _cached_rice_kernel(self, R_grid, sigma_off, R_id, dlnR):
        r"""
        Rice kernel of `_rice_kernel` on the first `n_ker` points of R_grid, cached.

        The kernel of the radii R < R_id only involves R' < R_id + 8 sigma_off, i.e. the
        first `n_ker` points of the logarithmic grid, and it does not depend on z.

        Returns
        -------
        n_ker: int
            Number of points of R_grid used by the kernel.
        inner, kernel: np.ndarray
            Output of `_rice_kernel` on R_grid[:n_ker].
        """
        n_ker = int(np.searchsorted(R_grid, R_id + 8.0 * sigma_off, side="right"))
        key = (float(sigma_off), float(R_id), float(R_grid[0]), float(dlnR), n_ker)
        if key not in self._rice_cache:
            if len(self._rice_cache) > 64:
                self._rice_cache.clear()
            self._rice_cache[key] = self._rice_kernel(
                R_grid[:n_ker], sigma_off, R_id, dlnR
            )
        return (n_ker,) + self._rice_cache[key]

    @staticmethod
    def _rice_kernel(R_grid, sigma_off, R_id, dlnR):
        r"""
        Rice kernel of the Rayleigh miscentering for the radii R_grid < R_id.

        Parameters
        ----------
        R_grid: np.ndarray
            Logarithmic radial grid (units : Mpc / h), with spacing dlnR.
        sigma_off: float
            Scale of the Rayleigh miscentering distribution (units : Mpc / h).
        R_id: float
            The kernel is computed for R_grid < R_id.
        dlnR: float
            Logarithmic spacing of R_grid.

        Returns
        -------
        inner: np.ndarray
            Mask of the radii R_grid < R_id.
        kernel: np.ndarray
            Kernel with the integration weights (dR' = R' dlnR'), normalized to
            unit integral, shape (inner.sum(), R_grid.size).
        """
        # i0e(t) = exp(-t) I0(t): exp[-(x^2+y^2)/2s^2] I0(xy/s^2) = exp[-(x-y)^2/2s^2] i0e(xy/s^2)
        inner = R_grid < R_id
        x, y = R_grid[inner, np.newaxis], R_grid[np.newaxis, :]
        kernel = (
            y**2.0
            / sigma_off**2.0
            * np.exp(-0.5 * (x - y) ** 2.0 / sigma_off**2.0)
            * i0e(x * y / sigma_off**2.0)
        )
        weights = np.full(R_grid.size, dlnR)
        weights[[0, -1]] *= 0.5
        kernel *= weights[np.newaxis, :]
        kernel /= kernel.sum(axis=1)[:, np.newaxis]  # int K dR' = 1
        return inner, kernel

    def surface_mass_density_2h_off(self, R, z, sigma_off, radius_units="Mpc/h"):
        r"""
        Miscentered surface 2-halo matter density profile.

        Computes the cosmological unbiased surface 2-halo density profile at
        radius R, averaged over a Rayleigh miscentering distribution
        (see `_miscentered_2h_conv`).

        Parameters
        ----------
        R: np.ndarray
            Radial points (units : Mpc / h)
        z: np.ndarray
            Redshift.
        sigma_off: float
            Scale of the Rayleigh miscentering distribution (units : Mpc / h).
        radius_units: str
            Unit for the input radius. Accepted values are:
            "Mpc/h", "radians", "degrees", "arcmin", "arcsec".

        Returns
        -------
        Sigma: np.ndarray
            Miscentered 2-halo surface mass density profile
            (units : h * Msun / pc**2). Shape: (z.size, R.size).
        """
        return self._miscentered_2h_conv(
            R, z, sigma_off, excess=False, radius_units=radius_units
        )

    def excess_surface_mass_density_2h_off(self, R, z, sigma_off, radius_units="Mpc/h"):
        r"""
        Miscentered excess surface 2-halo matter density profile.

        Computes the cosmological unbiased excess surface 2-halo density
        profile at radius R around the offset centre, averaged over a Rayleigh
        miscentering distribution (see `_miscentered_2h_conv`).

        Parameters
        ----------
        R: np.ndarray
            Radial points (units : Mpc / h)
        z: np.ndarray
            Redshift.
        sigma_off: float
            Scale of the Rayleigh miscentering distribution (units : Mpc / h).
        radius_units: str
            Unit for the input radius. Accepted values are:
            "Mpc/h", "radians", "degrees", "arcmin", "arcsec".

        Returns
        -------
        DeltaSigma: np.ndarray
            Miscentered 2-halo excess surface mass density profile
            (units : h * Msun / pc**2). Shape: (z.size, R.size).
        """
        return self._miscentered_2h_conv(
            R, z, sigma_off, excess=True, radius_units=radius_units
        )

    def _miscentered_2h_semiapprox(
        self, func_2h, R, z, sigma_off, radius_units="Mpc/h"
    ):
        r"""
        Miscentered 2-halo term in the semi-approximated form.

        For a fixed miscentering offset :math:`R_{\rm off}`, the azimuthal
        average of the 2-halo profile around the offset centre is approximated as
        :math:`f(\max(R, R_{\rm off}))`, with :math:`f` the centered 2-halo
        profile. The result is then averaged over the Rayleigh miscentering
        distribution of scale `sigma_off`, integrating in :math:`\ln R_{\rm off}`
        between its 0.01% and 99.99% quantiles.

        The approximation is accurate for the surface density (~1% at all radii
        for sigma_off = 0.2 Mpc/h). Applied to the excess surface density:
        the 2-halo excess surface density is biased at R < a few
        sigma_off.

        Parameters
        ----------
        func_2h : function
            Function that computes the centered 2h term. It must take
            (R, z, radius_units) inputs, and output shape (z.size, R.size)
        R: np.ndarray
            Radial points (units : Mpc / h)
        z: np.ndarray
            Redshift.
        sigma_off: float
            Scale of the Rayleigh miscentering distribution (units : Mpc / h).
        radius_units: str
            Unit for the input radius. Accepted values are:
            "Mpc/h", "radians", "degrees", "arcmin", "arcsec".

        Returns
        -------
        profile: np.ndarray
            Miscentered 2-halo profile (units : h * Msun / pc**2).
            Shape: (z.size, R.size).
        """
        z = np.atleast_1d(z)

        # radius in Mpc/h with shape (z.size, R.size)
        if radius_units.lower() != "mpc/h":
            D_A = (
                self.halo_model_properties.angular_diameter_distance(z)
                * self.background.h
            )  # Mpc / h
            R_mpc = convert_distance(R, radius_units, "Mpc/h", D_A[:, np.newaxis])
        else:
            R_mpc = np.broadcast_to(np.atleast_1d(R), (z.size, np.size(R)))

        # miscentering offset grid, log-spaced
        ln_roff = np.linspace(
            np.log(rayleigh.ppf(1.0e-4, scale=sigma_off)),
            np.log(rayleigh.ppf(1.0 - 1.0e-4, scale=sigma_off)),
            self.roff_grid_size,
        )
        roff = np.exp(ln_roff)

        # evaluate the centered 2h term at R and at R_off with a single call
        R_eval = np.concatenate(
            [R_mpc, np.broadcast_to(roff, (z.size, roff.size))], axis=1
        )
        profile_eval = func_2h(R_eval, z, "Mpc/h")
        profile_R = profile_eval[:, : R_mpc.shape[1]]
        profile_roff = profile_eval[:, R_mpc.shape[1] :]

        # profile around each offset centre, shape (z.size, roff.size, R.size)
        profile_off = np.where(
            R_mpc[:, np.newaxis, :] > roff[np.newaxis, :, np.newaxis],
            profile_R[:, np.newaxis, :],
            profile_roff[:, :, np.newaxis],
        )

        # average over the Rayleigh distribution, dR_off = R_off dlnR_off
        weights = rayleigh.pdf(roff, scale=sigma_off) * roff
        return np.trapezoid(
            profile_off * weights[np.newaxis, :, np.newaxis], x=ln_roff, axis=1
        )

    def surface_mass_density_2h_off_semiapprox(
        self, R, z, sigma_off, radius_units="Mpc/h"
    ):
        r"""
        Miscentered surface 2-halo matter density profile.

        Computes the cosmological unbiased surface 2-halo density profile at
        radius R, averaged over a Rayleigh miscentering distribution in the
        semi-approximated form (see `_miscentered_2h_semiapprox`).

        Parameters
        ----------
        R: np.ndarray
            Radial points (units : Mpc / h)
        z: np.ndarray
            Redshift.
        sigma_off: float
            Scale of the Rayleigh miscentering distribution (units : Mpc / h).
        radius_units: str
            Unit for the input radius. Accepted values are:
            "Mpc/h", "radians", "degrees", "arcmin", "arcsec".

        Returns
        -------
        Sigma: np.ndarray
            Miscentered 2-halo surface mass density profile
            (units : h * Msun / pc**2). Shape: (z.size, R.size).
        """
        return self._miscentered_2h_semiapprox(
            self.halo_model_properties.surface_mass_density_2h,
            R,
            z,
            sigma_off,
            radius_units=radius_units,
        )

    def excess_surface_mass_density_2h_off_semiapprox(
        self, R, z, sigma_off, radius_units="Mpc/h"
    ):
        r"""
        Miscentered excess surface 2-halo matter density profile.

        Computes the cosmological unbiased excess surface 2-halo density
        profile at radius R, averaged over a Rayleigh miscentering distribution
        in the semi-approximated form (see `_miscentered_2h_semiapprox`).

        Parameters
        ----------
        R: np.ndarray
            Radial points (units : Mpc / h)
        z: np.ndarray
            Redshift.
        sigma_off: float
            Scale of the Rayleigh miscentering distribution (units : Mpc / h).
        radius_units: str
            Unit for the input radius. Accepted values are:
            "Mpc/h", "radians", "degrees", "arcmin", "arcsec".

        Returns
        -------
        DeltaSigma: np.ndarray
            Miscentered 2-halo excess surface mass density profile
            (units : h * Msun / pc**2). Shape: (z.size, R.size).
        """
        return self._miscentered_2h_semiapprox(
            self.halo_model_properties.excess_surface_mass_density_2h,
            R,
            z,
            sigma_off,
            radius_units=radius_units,
        )
