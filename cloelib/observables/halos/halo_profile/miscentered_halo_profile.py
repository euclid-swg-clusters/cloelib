import numpy as np
from scipy.integrate import cumulative_simpson

from cloelib.observables.halos.halo_model_properties import HaloModelProperties

from .bmo_halo_profile import BMOHaloProfile
from .miscentered_halo_profile_base import MiscenteredHaloProfileBase
from .nfw_halo_profile import NFWHaloProfile


class MiscenteredHaloProfile(MiscenteredHaloProfileBase):
    r"""
    Miscentered halo profile from the exact average over the miscentering offsets.

    Numerical alternative to :class:`EmulatorMiscenteredHaloProfile`, with the same
    interface (e.g. as the ``miscentered_profile`` of ``ClusterWeakLensing``). For a
    Rayleigh distribution of the offsets with scale :math:`\sigma_\mathrm{off}`
    (Eq. 8 of `Johnston et al. 2007 <https://arxiv.org/pdf/0709.1159.pdf>`_), the
    azimuthally averaged surface density around the offset centre is the convolution
    of the centered profile (BMO or NFW) with the Rice distribution of the distance
    from the true centre:

    .. math::

        \Sigma_\mathrm{off}(R) = \int_0^\infty dR'\, \frac{R'}{\sigma_\mathrm{off}^2}
        e^{-(R^2 + R'^2)/2\sigma_\mathrm{off}^2}\, I_0\left(\frac{R R'}
        {\sigma_\mathrm{off}^2}\right) \Sigma(R')

    and :math:`\Delta\Sigma_\mathrm{off}(R) = \bar\Sigma_\mathrm{off}(<R) -
    \Sigma_\mathrm{off}(R)`, i.e. the tangential shear around the offset centre.
    The centered profile is evaluated on a logarithmic grid of radii, and the kernel,
    the mean within R and the interpolation at the requested radii are applied as
    one linear operator, cached for each (sigma_off, R). The surface and excess
    surface densities are computed together, and the result is kept for the
    request of the other one with the same arguments.
    The 2-halo term is the miscentered one of :class:`MiscenteredHaloProfileBase`.

    Parameters
    ----------
    halo_model_properties : HaloModelProperties
        HaloModelProperties object carrying the cosmology.
    overdensity_type : str, optional
        Overdensity type, default ``"vir"``.
    overdensity : int, optional
        Overdensity value, default ``200``.
    profile_model : str, optional
        Centered profile, ``"BMO"`` (`Baltz et al. 2009
        <https://ui.adsabs.harvard.edu/abs/2009JCAP...01..015B/abstract>`_) or
        ``"NFW"``. Default ``"BMO"``.
    trunc_fact : float, optional
        Truncation radius of the BMO profile in units of the overdensity radius
        (not used by the NFW profile). Default ``3.0``.
    two_halo : str, optional
        If ``"sum"``, the 1-halo and miscentered 2-halo profile are summed.
        If ``"max"``, the maximum between them is considered at each point.
        If ``"None"``, the 2-halo is not included. Default is ``"None"``.
    two_halo_miscentering : str, optional
        Form of the miscentered 2-halo term, ``"exact"`` or ``"semiapprox"``
        (see :class:`MiscenteredHaloProfileBase`). Default ``"exact"``.
    roff_grid_size : int, optional
        Number of grid points of the integration over the miscentering offset
        in the semi-approximated miscentered 2-halo term. Default ``50``.
    misc_2h_R_min, misc_2h_dlnR, misc_2h_n_sigma : float, optional
        Grid settings of the exact miscentered 2-halo term
        (see :class:`MiscenteredHaloProfileBase`).
    misc_1h_R_min : float, optional
        Minimum radius (Mpc/h) of the logarithmic grid of the miscentered 1-halo
        term; the miscentered profile is taken constant below it in the mean
        within R. Default ``1e-4``.
    misc_1h_dlnR : float, optional
        Logarithmic spacing of the grid of the miscentered 1-halo term.
        Default ``0.02``.

    Notes
    -----
    Compared with a brute-force average over the offsets and the angles, for
    0.05 <= sigma_off <= 0.5 Mpc/h and 0.1 <= R <= 30 Mpc/h, the 1-halo term with
    the default grid is accurate to 4e-4 (surface density) and 1e-4 (excess surface
    density).
    """

    def __init__(
        self,
        halo_model_properties: HaloModelProperties,
        overdensity_type: str = "vir",
        overdensity: int = 200,
        profile_model: str = "BMO",
        trunc_fact: float = 3.0,
        two_halo: str = "None",
        two_halo_miscentering: str = "exact",
        roff_grid_size: int = 50,
        misc_2h_R_min: float = 1.0e-3,
        misc_2h_dlnR: float = 0.02,
        misc_2h_n_sigma: float = 25.0,
        misc_1h_R_min: float = 1.0e-4,
        misc_1h_dlnR: float = 0.02,
    ):
        MiscenteredHaloProfileBase.__init__(
            self,
            halo_model_properties,
            overdensity_type=overdensity_type,
            overdensity=overdensity,
            two_halo=two_halo,
            two_halo_miscentering=two_halo_miscentering,
            roff_grid_size=roff_grid_size,
            misc_2h_R_min=misc_2h_R_min,
            misc_2h_dlnR=misc_2h_dlnR,
            misc_2h_n_sigma=misc_2h_n_sigma,
        )
        # centered 1-halo profile
        if profile_model.lower() == "bmo":
            self._centered = BMOHaloProfile(
                halo_model_properties,
                overdensity_type=overdensity_type,
                overdensity=overdensity,
                trunc_fact=trunc_fact,
            )
        elif profile_model.lower() == "nfw":
            self._centered = NFWHaloProfile(
                halo_model_properties,
                overdensity_type=overdensity_type,
                overdensity=overdensity,
            )
        else:
            raise ValueError(
                f"profile_model must be 'BMO' or 'NFW', got {profile_model}."
            )
        self.profile_model = profile_model
        self.trunc_fact = trunc_fact
        self.misc_1h_R_min = misc_1h_R_min
        self.misc_1h_dlnR = misc_1h_dlnR
        # linear operators of the miscentered 1-halo term, see `_operator`
        self._operator_cache = {}
        # last miscentered 1-halo term computed: (key, (Sigma_off, DeltaSigma_off))
        self._last_1h = (None, None)

    def _operator(self, R, sigma_off):
        r"""
        Linear operator from the centered profile on the radial grid to the
        miscentered surface and excess surface densities at R, cached.

        Parameters
        ----------
        R : np.ndarray
            Projected radii (Mpc/h), shape ``(R.size,)``.
        sigma_off : float
            Scale of the Rayleigh miscentering distribution (Mpc/h).

        Returns
        -------
        R_grid : np.ndarray
            Logarithmic radial grid (Mpc/h), shape ``(N,)``.
        operator : np.ndarray
            Shape ``(N, 2 R.size)``: ``Sigma(R_grid) @ operator`` gives
            ``[Sigma_off(R), DeltaSigma_off(R)]``.
        """
        R = np.ascontiguousarray(R, dtype=float)
        R_min, dlnR = self.misc_1h_R_min, self.misc_1h_dlnR
        key = (float(sigma_off), R.tobytes(), R_min, dlnR)
        if key in self._operator_cache:
            return self._operator_cache[key]

        # the kernel of the radii up to R.max() involves R' < R.max() + 8 sigma_off
        R_max = R.max() + 8.0 * sigma_off
        R_grid = np.exp(np.arange(np.log(R_min), np.log(R_max) + dlnR, dlnR))
        lnR_grid = np.log(R_grid)
        # Rice kernel for all the radii of the grid: (N, N), unit integral
        _, kernel = self._rice_kernel(R_grid, sigma_off, np.inf, dlnR)
        # applied to unit profiles (rows): Sigma_off and DeltaSigma_off on the grid
        Sigma_off = kernel.T
        cumulative = (
            cumulative_simpson(
                Sigma_off * R_grid**2.0, x=lnR_grid, axis=-1, initial=0.0
            )
            + 0.5 * Sigma_off[:, :1] * R_min**2.0
        )
        DeltaSigma_off = 2.0 * cumulative / R_grid**2.0 - Sigma_off
        # cubic Lagrange interpolation in ln R at the requested radii, between the
        # grid points j + 1 and j + 2 (weights of the points j, ..., j + 3)
        lnR = np.log(np.maximum(R, R_min))
        j = np.clip(np.searchsorted(lnR_grid, lnR) - 2, 0, R_grid.size - 4)
        t = (lnR - lnR_grid[j]) / dlnR
        weights = (
            -(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0,
            t * (t - 2.0) * (t - 3.0) / 2.0,
            -t * (t - 1.0) * (t - 3.0) / 2.0,
            t * (t - 1.0) * (t - 2.0) / 6.0,
        )
        operator = np.concatenate(
            [
                sum(P[:, j + k] * weight for k, weight in enumerate(weights))
                for P in (Sigma_off, DeltaSigma_off)
            ],
            axis=1,
        )
        if len(self._operator_cache) > 64:
            self._operator_cache.clear()
        self._operator_cache[key] = (R_grid, operator)
        return R_grid, operator

    def _miscentered_1h(self, R_mpc, RDelta, densityThreshold, c, sigma_off):
        r"""
        Miscentered 1-halo surface and excess surface densities.

        Parameters
        ----------
        R_mpc : np.ndarray
            Radii (Mpc/h), shape ``(1, 1, R.size)``, or ``(z.size, 1, R.size)`` for
            radii depending on z (angular units).
        RDelta : np.ndarray
            Overdensity radius (Mpc/h), shape ``(z.size, M.size, 1)``.
        densityThreshold : np.ndarray
            Threshold density (h Msun / Mpc**3), shape ``(z.size, 1, 1)``.
        c : float
            Concentration.
        sigma_off : float
            Scale of the Rayleigh miscentering distribution (Mpc/h).

        Returns
        -------
        Sigma_off, DeltaSigma_off : np.ndarray
            Miscentered 1-halo surface and excess surface densities
            (h Msun / pc**2), each with shape ``(z.size, M.size, R.size)``.
        """
        if not sigma_off > 0.0:
            raise ValueError(f"sigma_off must be positive, got {sigma_off}.")
        # the result depends on the cosmology only through these arguments
        key = tuple(
            np.ascontiguousarray(a, dtype=float).tobytes()
            for a in (R_mpc, RDelta, densityThreshold, c)
        ) + (R_mpc.shape, RDelta.shape, float(sigma_off))
        if self._last_1h[0] == key:
            return self._last_1h[1]

        R_rows = R_mpc[:, 0, :]
        if R_rows.shape[0] == 1:
            R_grid, operator = self._operator(R_rows[0], sigma_off)
            out = (
                self._centered._surface_mass_density_1h(
                    R_grid[np.newaxis, np.newaxis, :], RDelta, densityThreshold, c
                )
                @ operator
            )
        else:
            rows = []
            for i in range(R_rows.shape[0]):
                R_grid, operator = self._operator(R_rows[i], sigma_off)
                rows.append(
                    self._centered._surface_mass_density_1h(
                        R_grid[np.newaxis, np.newaxis, :],
                        RDelta[i : i + 1],
                        densityThreshold[i : i + 1],
                        c,
                    )
                    @ operator
                )
            out = np.concatenate(rows, axis=0)
        n_R = R_rows.shape[1]
        result = (out[..., :n_R], out[..., n_R:])
        self._last_1h = (key, result)
        return result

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
        Sigma_off = self._miscentered_1h(
            *self.surface_mass_density_args(R, z, M, radius_units=radius_units),
            c=c,
            sigma_off=sigma_off,
        )[0]
        if self.two_halo != "None":
            # miscentered 2-halo term, with the same miscentering distribution
            Sigma_off = self._include_miscentered_2h(
                Sigma_off, R, z, sigma_off, halo_bias, radius_units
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
        DeltaSigma_off = self._miscentered_1h(
            *self.surface_mass_density_args(R, z, M, radius_units=radius_units),
            c=c,
            sigma_off=sigma_off,
        )[1]
        if self.two_halo != "None":
            # miscentered 2-halo term, with the same miscentering distribution
            DeltaSigma_off = self._include_miscentered_2h(
                DeltaSigma_off, R, z, sigma_off, halo_bias, radius_units, excess=True
            )

        self.check_profile_shape(R, z, M, DeltaSigma_off)

        return DeltaSigma_off
