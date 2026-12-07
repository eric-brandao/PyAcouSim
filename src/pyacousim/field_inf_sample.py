r"""
Sound fields above infinite acoustically reacting surfaces.

This module implements numerical integration methods for
predicting the sound pressure and vertical particle velocity
due to a monopole source above an infinite material surface.

Two material reaction models are considered:

- Locally reacting (LR) surfaces, using the Di and Gilbert
  formulation.
- Non-locally reacting (NLR) material layers over a rigid
  backing, using the Sommerfeld integral formulation.

The numerical integration methods can be used as reference
solutions for validating approximate methods, such as the
direct discrete complex image method (dDCIM).

The module also provides functionality for calculating acoustic
impedance, adding measurement noise and visualizing the
simulated sound fields and source-receiver configurations.
"""

import numpy as np
import scipy
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from tqdm import tqdm
from pyacoucore import utils
from pyacoucore.plotting import plot_spk_all_recs
from pyacoucore.plotting import plot_sr, plot_flat_sample, plot_sample_box

class LRInfSph:
    r"""
    Sound field above an infinite locally reacting surface.

    Calculate the sound pressure and normalized vertical particle
    velocity due to a monopole source above an infinite locally
    reacting surface using the Di and Gilbert formulation.

    The sound field is represented by the contributions of the
    real source, a geometrical image source and an impedance-dependent
    correction term evaluated by numerical integration.

    Parameters
    ----------
    controls : ControlsAir
        Air properties and frequency discretization.
    material : PorousAbsorber
        Material object containing the surface impedance.
    source : Source
        Sound source configuration. Only the first source
        position is considered.
    receivers : Receiver
        Receiver array configuration.

    Attributes
    ----------
    controls : ControlsAir
        Air properties and frequency discretization.
    material : PorousAbsorber
        Material properties.
    source : Source
        Sound source configuration.
    receivers : Receiver
        Receiver array configuration.
    beta : numpy.ndarray, shape (N_freq,)
        Complex normalized surface admittance.
    hs : float
        Source height above the material surface, in meters.
    zr : numpy.ndarray, shape (N_rec,)
        Receiver heights above the material surface, in meters.
    r : numpy.ndarray, shape (N_rec,)
        Horizontal distances between the source and receivers,
        in meters.
    r1 : numpy.ndarray, shape (N_rec,)
        Distances between the real source and receivers, in meters.
    r2 : numpy.ndarray, shape (N_rec,)
        Distances between the geometrical image source and
        receivers, in meters.
    pres_mtx : numpy.ndarray, shape (N_rec, N_freq)
        Complex sound pressure spectra. Available after calling
        ``predict_p_spk``.
    uz_mtx : numpy.ndarray, shape (N_rec, N_freq)
        Complex normalized vertical particle velocity spectra.
        Available after calling ``predict_uz_spk``.
    z_mtx : numpy.ndarray, shape (N_rec, N_freq)
        Complex normalized acoustic impedance at the receiver
        positions. Available after calling ``compute_impedance``
        or ``add_noise`` when particle velocity data are available.

    Notes
    -----
    The material surface is located at :math:`z=0`.

    The adopted time convention is :math:`e^{j\omega t}`.

    The pressure field is calculated using a unit-amplitude
    spherical wave kernel:

    .. math::

        G(k,D) = \frac{e^{-jkD}}{D}.

    The normalized vertical particle velocity is defined as

    .. math::

        \tilde{u}_z = -\rho_0 c_0 u_z,

    where positive velocity is directed towards the material.

    The numerical integration is performed separately for the
    real and imaginary parts of the integrand using
    ``scipy.integrate.quad``.

    See Also
    --------
    NLRInfSph
    """

    def __init__(self, controls, material, source, receivers):
        r"""
        Initialize the locally reacting sound field model.

        Store the simulation objects, calculate the normalized
        surface admittance and initialize the geometrical
        parameters of the source-receiver configuration.

        The normalized surface admittance is calculated as

        .. math::

            \beta = \frac{\rho_0 c_0}{Z_s},

        using the first incidence angle of the material's
        surface impedance matrix.
        """
        self.controls = controls
        self.material = material
        self.source = source
        self.receivers = receivers
        self.beta = (self.controls.rho0 * self.controls.c0) / self.material.Zs[0, :]
        self.r, self.hs, self.zr, self.r1, self.r2 = self.get_rec_parameters()

    def get_rec_parameters(self):
        r"""
        Compute the geometrical parameters of the source-receiver
        configuration.

        The material surface is located at z = 0. Only the first
        source position is considered.

        Returns
        -------
        r : numpy.ndarray
            Horizontal distances between the source and receivers,
            in meters, with shape (N_rec,).
        hs : float
            Source height above the material surface, in meters.
        zr : numpy.ndarray
            Receiver heights above the material surface, in meters,
            with shape (N_rec,).
        r1 : numpy.ndarray
            Distances between the real source and receivers,
            in meters, with shape (N_rec,).
        r2 : numpy.ndarray
            Distances between the geometrical image source and
            receivers, in meters, with shape (N_rec,).

        Notes
        -----
        The horizontal distance is calculated as

        .. math::

            r = \sqrt{(x_s-x_r)^2+(y_s-y_r)^2}.

        The distances to the real and geometrical image sources
        are given, respectively, by

        .. math::

            D_1 = \sqrt{r^2+(z_s-z_r)^2},

        .. math::

            D_2 = \sqrt{r^2+(z_s+z_r)^2}.
        """
            
        r = ((self.source.coord[0, 0] - self.receivers.coord[:,0]) ** 2 +\
                (self.source.coord[0, 1] - self.receivers.coord[:,1]) ** 2) ** 0.5  # Horizontal distance 
        hs = self.source.coord[0,2]
        zr = self.receivers.coord[:,2]  # Receiver height
        r1 = (r ** 2 + (self.source.coord[0, 2] - zr) ** 2) ** 0.5  # Euclidean dist. related to the real source
        r2 = (r ** 2 + (self.source.coord[0, 2] + zr) ** 2) ** 0.5  # Euclidean dist. related to the image source
        return r, hs, zr, r1, r2

    def complex_distance(self, q, r, zr):
        r"""
        Calculate the distance between a complex image source
        and a receiver.

        Parameters
        ----------
        q : float
            Integration variable representing the imaginary
            displacement of the image source, in meters.
        r : float
            Horizontal distance between the source and receiver,
            in meters.
        zr : float
            Receiver height above the material surface, in meters.

        Returns
        -------
        Dq : complex
            Complex source-receiver distance, in meters.

        Notes
        -----
        The complex distance is defined as

        .. math::

            D_q = \sqrt{r^2 + (h_s + z_r - jq)^2},

        where :math:`h_s` is the source height.
        """
        return np.sqrt(r**2 + (self.hs + zr - 1j*q)**2)

    def integrand_p(self, q, k, beta, r, zr):
        r"""
        Evaluate the integrand of the pressure correction term.

        Parameters
        ----------
        q : float
            Integration variable, in meters.
        k : float
            Acoustic wavenumber in air, in rad/m.
        beta : complex
            Normalized surface admittance.
        r : float
            Horizontal distance between the source and receiver,
            in meters.
        zr : float
            Receiver height above the material surface, in meters.

        Returns
        -------
        fq : complex
            Complex value of the pressure integrand.

        Notes
        -----
        The integrand is defined as

        .. math::

            f_p(q) = e^{-qk\beta}\frac{e^{-jkD_q}}{D_q},

        where :math:`D_q` is the complex source-receiver distance.

        See Also
        --------
        complex_distance
        predict_p_spk
        """
        Dq = self.complex_distance(q, r, zr)
        return np.exp(-q * k * beta) * np.exp(-1j * k * Dq) / Dq
   
    def predict_p_spk(self, upper_int_limit=20):
        r"""
        Predict sound pressure spectra above a locally reacting surface.

        Calculate the complex sound pressure at all receiver
        positions and frequencies using the Di and Gilbert
        formulation.

        Parameters
        ----------
        upper_int_limit : float, default=20
            Upper integration limit, in meters, used to approximate
            the integral over the semi-infinite domain.

        Notes
        -----
        The sound pressure is calculated as

        .. math::

            p = \frac{e^{-jkD_1}}{D_1}
            + \frac{e^{-jkD_2}}{D_2}
            - 2k\beta I_p,

        where :math:`D_1` and :math:`D_2` are the distances to
        the real and geometrical image sources, respectively,
        and

        .. math::

            I_p = \int_0^\infty
            e^{-qk\beta}\frac{e^{-jkD_q}}{D_q}\,dq.

        The integral is evaluated numerically up to
        ``upper_int_limit`` using ``scipy.integrate.quad``,
        separately for its real and imaginary parts.

        The results are stored in the attribute ``pres_mtx``,
        with shape (N_rec, N_freq).

        See Also
        --------
        integrand_p
        predict_uz_spk
        """
        self.pres_mtx = np.zeros((self.receivers.coord.shape[0], len(self.controls.k0)),
                                 dtype=complex)
        bar = tqdm(total=len(self.controls.k0)*self.receivers.coord.shape[0],
                   desc='Calculating pressure spk (all receivers)', ascii=False)

        for jf, k0 in enumerate(self.controls.k0):
            beta = self.beta[jf]
            for jrec, r_coord in enumerate(self.receivers.coord):
                # Receiver-specific geometrical parameters
                r = self.r[jrec]
                zr = self.zr[jrec]
                r1 = self.r1[jrec]
                r2 = self.r2[jrec]
                # Integrand
                fq_r = lambda q: np.real(self.integrand_p(q, k0, beta, r, zr))
                fq_i = lambda q: np.imag(self.integrand_p(q, k0, beta, r, zr))
                # Integration
                Iq_real = scipy.integrate.quad(fq_r, 0.0, upper_int_limit)
                Iq_imag = scipy.integrate.quad(fq_i, 0.0, upper_int_limit)
                Iq = Iq_real[0] + 1j * Iq_imag[0]
                # Pressure
                self.pres_mtx[jrec, jf] = (
                    np.exp(-1j * k0 * r1) / r1
                    + np.exp(-1j * k0 * r2) / r2
                    - 2 * k0 * beta * Iq)
                bar.update(1)
        bar.close()

    def integrand_uz(self, q, k, beta, r, zr):
        r"""
        Evaluate the integrand of the vertical particle velocity
        correction term.

        Parameters
        ----------
        q : float
            Integration variable, in meters.
        k : float
            Acoustic wavenumber in air, in rad/m.
        beta : complex
            Normalized surface admittance.
        r : float
            Horizontal distance between the source and receiver,
            in meters.
        zr : float
            Receiver height above the material surface, in meters.

        Returns
        -------
        fq : complex
            Complex value of the normalized vertical particle
            velocity integrand.

        Notes
        -----
        The integrand is obtained from the pressure integrand
        and is defined as

        .. math::

            f_u(q) = f_p(q)
            \frac{h_s + z_r - jq}{D_q}
            \left(1 + \frac{1}{jkD_q}\right),

        where :math:`f_p(q)` is the pressure integrand and
        :math:`D_q` is the complex source-receiver distance.

        See Also
        --------
        complex_distance
        integrand_p
        predict_uz_spk
        """
        Dq = self.complex_distance(q, r, zr)

        return (self.integrand_p(q, k, beta, r, zr)
            * (self.hs + zr - 1j*q) / Dq
            * (1 + 1 / (1j * k * Dq)))

    def predict_uz_spk(self, upper_int_limit=20):
        r"""
        Predict vertical particle velocity spectra above a locally
        reacting surface.

        Calculate the complex normalized vertical particle
        velocity at all receiver positions and frequencies
        using the Di and Gilbert formulation.

        Parameters
        ----------
        upper_int_limit : float, default=20
            Upper integration limit, in meters, used to approximate
            the integral over the semi-infinite domain.

        Notes
        -----
        The normalized vertical particle velocity is calculated as

        .. math::

            \tilde{u}_z = u_1 - u_2 + 2k\beta I_u,

        where the contributions associated with the real and
        geometrical image sources are given by

        .. math::

            u_1 = \frac{e^{-jkD_1}}{D_1}
            \left(1 + \frac{1}{jkD_1}\right)
            \frac{h_s-z_r}{D_1},

        .. math::

            u_2 = \frac{e^{-jkD_2}}{D_2}
            \left(1 + \frac{1}{jkD_2}\right)
            \frac{h_s+z_r}{D_2},

        and the integral correction term is given by

        .. math::

            I_u = \int_0^\infty f_u(q)\,dq.

        The integral is evaluated numerically up to
        ``upper_int_limit`` using ``scipy.integrate.quad``,
        separately for its real and imaginary parts.

        The adopted velocity convention is

        .. math::

            \tilde{u}_z = -\rho_0 c_0 u_z.

        The results are stored in the attribute ``uz_mtx``,
        with shape (N_rec, N_freq).

        See Also
        --------
        integrand_uz
        predict_p_spk
        compute_impedance
        """

        self.uz_mtx = np.zeros((self.receivers.coord.shape[0], len(self.controls.k0)),
                                dtype=complex)

        bar = tqdm(total=len(self.controls.k0)*self.receivers.coord.shape[0],
                   desc='Calculating particle velocity spk (all receivers)', ascii=False)

        for jf, k0 in enumerate(self.controls.k0):
            beta = self.beta[jf]
            for jrec in range(self.receivers.coord.shape[0]):
                # Receiver-specific geometrical parameters
                r = self.r[jrec]
                zr = self.zr[jrec]
                r1 = self.r1[jrec]
                r2 = self.r2[jrec]

                # Real and imaginary parts of the integrand
                fq_r = lambda q: np.real(self.integrand_uz(q, k0, beta, r, zr))
                fq_i = lambda q: np.imag(self.integrand_uz(q, k0, beta, r, zr))

                # Numerical integration
                Iq_real = scipy.integrate.quad(fq_r, 0.0, upper_int_limit)
                Iq_imag = scipy.integrate.quad(fq_i, 0.0, upper_int_limit)

                Iq = Iq_real[0] + 1j * Iq_imag[0]

                # Direct contribution
                uz1 = (
                    np.exp(-1j * k0 * r1) / r1
                    * (1 + 1 / (1j * k0 * r1))
                    * (self.hs - zr) / r1
                )

                # Geometrical image contribution
                uz2 = (
                    np.exp(-1j * k0 * r2) / r2
                    * (1 + 1 / (1j * k0 * r2))
                    * (self.hs + zr) / r2
                )

                # Total particle velocity (legacy convention)
                self.uz_mtx[jrec, jf] = (uz1 - uz2 + 2 * k0 * beta * Iq)
                bar.update(1)
        bar.close()

    def compute_impedance(self):
        """
        Calculate the normalized acoustic impedance at all receivers.

        The impedance is calculated from the ratio between the
        sound pressure and the normalized vertical particle velocity.

        Raises
        ------
        AttributeError
            If the sound pressure or particle velocity has not
            been calculated.

        Notes
        -----
        The normalized impedance is defined as

        .. math::

            Z_{\\mathrm{norm}} = \\frac{p}{\\tilde{u}_z},

        where the adopted particle velocity convention is

        .. math::

            \\tilde{u}_z = -\\rho_0 c_0 u_z.

        The results are stored in the attribute ``z_mtx``.

        The calculated impedance corresponds to the local
        pressure-to-velocity ratio at the receiver positions,
        not necessarily to the material's surface impedance.

        Zero particle velocities may result in non-finite values.
        """
        if not hasattr(self, 'pres_mtx'):
            raise AttributeError('Sound pressure not calculated.')
        if not hasattr(self, 'uz_mtx'):
            raise AttributeError('Particle velocity not calculated.')
        self.z_mtx = self.pres_mtx / self.uz_mtx
    
    def _p_mult(self, upper_int_limit = 10, randomize = False, amp_min = 0.0002, amp_max = 20):
        """ Calculates the sound pressure spectrum under diffuse field for receivers

        We can do it more general later, because it is a matter of summing source contributions.
            
        This method calculates the sound pressure spectrum for a distribution of sources at all receivers.
        It considers that the integration can be done once by considering a sumation of the contributions of
        all sound sources in the integrand.

        Parameters
        ----------
        upper_int_limit : float
            upper bound of the integral
        randomize : bool
            wether each sound source has a random amplitude (default is False)
        amp_min : float
            minimum amplitude of sound sources (default 0.0002 Pa or 20 dB)
        amp_max : float
            maximum amplitude of sound sources (default 20 Pa or 120 dB)
        """
        # get array of source heights
        hs = self.sources.coord[:,2]
        # initialize
        pres_rec = np.zeros((self.receivers.coord.shape[0], len(self.controls.freq)), dtype = complex)
        # loop over receivers
        for jrec, r_coord in enumerate(self.receivers.coord):
            # get arrays of distances
            r = ((self.sources.coord[:,0] - r_coord[0])**2 + (self.sources.coord[:,1] - r_coord[1])**2)**0.5 # horizontal distance source-receiver
            zr = r_coord[2]  # receiver height
            r1 = (r ** 2 + (hs - zr) ** 2) ** 0.5
            r2 = (r ** 2 + (hs + zr) ** 2) ** 0.5
            # setup progressbar
            print('Calculate sound pressure for receiver {}'.format(jrec+1))
            # bar = ChargingBar('Processing sound pressure (NLR)', max=len(self.controls.k0), suffix='%(percent)d%%')
            bar = self.tqdm(total = len(self.controls.k0),
                           desc = 'Processing diffuse sound pressure')
            # seed randomizition
            np.random.seed(0)
            # self.q = np.zeros((len(self.controls.freq), len(self.sources.coord)), dtype = complex)
            for jf, k0 in enumerate(self.controls.k0):
                # randomization of pressure
                if randomize:
                    amp = np.random.uniform(low = amp_min, high = amp_max, size = len(self.sources.coord))
                    phase = np.random.uniform(low = 0, high = 2*np.pi, size = len(self.sources.coord))
                    qs = amp * np.exp(1j*phase)
                    # self.q[jf,:] = q
                else:
                    qs = np.ones(len(self.sources.coord))
                # integrand
                fq = lambda q: (np.exp(-q * k0 * self.beta[jf])) *\
                    np.sum(qs * ((np.exp(-1j * k0 * (r**2 + (hs + zr - 1j*q)**2)**0.5)) /\
                    ((r**2 + (hs + zr - 1j*q)**2) ** 0.5)))
                fs_r = lambda q: np.real(fq(q))
                fs_i = lambda q: np.imag(fq(q))
                # Integrate
                Iq_real = integrate.quad(fs_r, 0.0, upper_int_limit)
                Iq_imag = integrate.quad(fs_i, 0.0, upper_int_limit)
                Iq = Iq_real[0] + 1j * Iq_imag[0]
                # Pressure
                pres_rec[jrec, jf] = (np.sum(qs * (np.exp(-1j * k0 * r1) / r1 + np.exp(-1j * k0 * r2) / r2)) -\
                    2 * k0 * self.beta[jf] * Iq)
                bar.update(1)
            bar.close()
        self.pres_s.append(pres_rec)

    def add_noise(self, snr=30, seed=0):
        """
        Add Gaussian noise to the simulated acoustic quantities.

        Noise is added to the sound pressure spectra. If particle
        velocity spectra are available, the normalized impedance
        is calculated before adding independent noise to the
        pressure, particle velocity and impedance spectra.

        Parameters
        ----------
        snr : float, default=30
            Target signal-to-noise ratio, in dB.
        seed : int or None, default=0
            Seed for the random number generator. If None,
            the generator is initialized using random entropy.

        Raises
        ------
        AttributeError
            If the sound pressure has not been calculated.

        Notes
        -----
        The prescribed SNR is enforced independently for each
        acoustic quantity and frequency, considering all receivers.

        The attributes ``pres_mtx``, ``uz_mtx`` and ``z_mtx``
        are overwritten with their noisy counterparts whenever
        applicable.

        Noise is added directly to the impedance calculated before
        perturbing the pressure and particle velocity. Therefore,
        the noisy impedance is not necessarily equal to the ratio
        between the noisy pressure and particle velocity.

        See Also
        --------
        compute_impedance
        pyacoucore.utils.add_noise
        """
        if not hasattr(self, 'pres_mtx'):
            raise AttributeError('Calculate the sound pressure before adding noise.')

        rng = np.random.default_rng(seed)
        has_uz = hasattr(self, 'uz_mtx')

        # Calculate impedance from clean data
        if has_uz:
            self.compute_impedance()

        # Add noise at each frequency
        for jf in range(self.pres_mtx.shape[1]):
            self.pres_mtx[:, jf] = utils.add_noise(self.pres_mtx[:, jf], snr=snr, seed=rng)
            if has_uz:
                self.uz_mtx[:, jf] = utils.add_noise(self.uz_mtx[:, jf], snr=snr, seed=rng)
                self.z_mtx[:, jf] = utils.add_noise(self.z_mtx[:, jf], snr=snr, seed=rng)
    
    def plot_pressure_magnitude(self, nrows=2, ncols=2,
                                figsize=None, xlims=None, ylims=None):
        """
        Plot the pressure magnitude spectra at all receivers.

        The receiver spectra are distributed as evenly as possible
        among the specified subplot axes.

        Parameters
        ----------
        nrows : int, optional
            Number of subplot rows. Default is 2.
        ncols : int, optional
            Number of subplot columns. Default is 2.
        figsize : tuple, optional
            Figure size in inches. If None, calculated automatically.
        xlims : tuple, optional
            Frequency axis limits in Hz.
        ylims : tuple, optional
            Pressure magnitude axis limits.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the spectral plots.
        ax : numpy.ndarray, shape (nrows, ncols)
            Array of matplotlib.axes.Axes objects.       
        """
        pres_dB = 20*np.log10(np.abs(self.pres_mtx))
        fig, ax = plot_spk_all_recs(self.controls.freq, pres_dB, 
                                    nrows=nrows, ncols=ncols, figsize = figsize, 
                                    xlims=xlims, ylims=ylims,
                                    ylabel=r"$|p|$ [dB]", label_prefix='R.',
                                    legend=True)
        return fig, ax

    def plot_uz_magnitude(self, nrows=2, ncols=2,
                          figsize=None, xlims=None, ylims=None):
        """
        Plot the z component of particle velocity magnitude spectra at all receivers.

        The receiver spectra are distributed as evenly as possible
        among the specified subplot axes.

        Parameters
        ----------
        nrows : int, optional
            Number of subplot rows. Default is 2.
        ncols : int, optional
            Number of subplot columns. Default is 2.
        figsize : tuple, optional
            Figure size in inches. If None, calculated automatically.
        xlims : tuple, optional
            Frequency axis limits in Hz.
        ylims : tuple, optional
            Pressure magnitude axis limits.        
        
        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the spectral plots.
        ax : numpy.ndarray, shape (nrows, ncols)
            Array of matplotlib.axes.Axes objects.
        """
        uz_dB = 20*np.log10(np.abs(self.uz_mtx))
        fig, ax = plot_spk_all_recs(self.controls.freq, uz_dB, 
                                    nrows=nrows, ncols=ncols, figsize = figsize, 
                                    xlims=xlims, ylims=ylims,
                                    ylabel=r"$|u_z|$ [dB]", label_prefix='R.',
                                    legend=True)
        return fig, ax

    def plot_scene(self, xlims=(-1, 1), ylims=(-1, 1), zlims=(0, 1)):
        """
        Plot the source-receiver configuration above a locally
        reacting surface.

        The scene includes the sound source, receiver array and
        a horizontal plane representing the infinite material
        surface at z = 0.

        Parameters
        ----------
        xlims : tuple, default=(-1, 1)
            Limits of the x-axis, in meters.
        ylims : tuple, default=(-1, 1)
            Limits of the y-axis, in meters.
        zlims : tuple, default=(0, 1)
            Limits of the z-axis, in meters.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the acoustic scene.
        ax : mpl_toolkits.mplot3d.axes3d.Axes3D
            Three-dimensional axes containing the acoustic scene.

        Notes
        -----
        The dimensions of the displayed material surface are
        determined from the horizontal axis limits and are used
        for visualization purposes only. The numerical model
        assumes an infinite surface.

        See Also
        --------
        pyacoucore.plotting.plot_sr
        pyacoucore.plotting.plot_flat_sample
        """
        fig, ax = plot_sr(self.source.coord, self.receivers.coord,
                          figsize=(8, 6), xlims=xlims, ylims=ylims, zlims=zlims,
                          elev=20, azim=-55, source_size=150, receiver_size=15,
                          legend=True)
        xmax = np.amax(np.asarray(xlims))
        ymax = np.amax(np.asarray(ylims))
        plot_flat_sample(ax, x_len = 2*xmax, y_len = 2*ymax, z=0.0, 
                         edgecolor='silver', linestyle='-', alpha=0.7)
        return fig, ax

    def save(self, filename='dDCISM', path=''):
            """
            Save the direct DCIM object to a pickle file.
    
            Parameters
            ----------
            filename : str, default='dDCISM'
                Name of the file without extension.
            path : str, default=''
                Directory where the file will be saved.
                Defaults to the current working directory.
    
            See Also
            --------
            pyacoucore.utils.save
            """
            utils.save(self, filename=filename, path=path)
    
    def load(self, filename='dDCISM', path=''):
        """
        Load a previously saved direct DCIM object.

        Parameters
        ----------
        filename : str, default='dDCISM'
            Name of the file without extension.
        path : str, default=''
            Directory containing the saved file.
            Defaults to the current working directory.

        Notes
        -----
        The attributes of the current object are replaced
        by those stored in the pickle file.

        Only load files from trusted sources.

        See Also
        --------
        pyacoucore.utils.load
        """
        utils.load(self, filename=filename, path=path)


class NLRInfSph(LRInfSph):
    r"""
    Sound field above an infinite non-locally reacting layer.

    Calculate the sound pressure and normalized vertical particle
    velocity due to a monopole source above an infinite material
    layer over a rigid backing.

    The sound field is evaluated by numerical integration in
    the horizontal wavenumber domain, accounting for wave
    propagation within the material layer.

    Parameters
    ----------
    controls : ControlsAir
        Air properties and frequency discretization.
    material : PorousAbsorber
        Material object containing the characteristic wavenumber,
        equivalent density, surface impedance and layer thickness.
    source : Source
        Sound source configuration. Only the first source
        position is considered.
    receivers : Receiver
        Receiver array configuration.

    Attributes
    ----------
    thickness : float
        Material layer thickness, in meters.
    m : numpy.ndarray, shape (N_freq,)
        Ratio between the air density and the complex equivalent
        density of the material.
    n : numpy.ndarray, shape (N_freq,)
        Ratio between the characteristic wavenumber of the
        material and the acoustic wavenumber in air.

    Notes
    -----
    The material is described as an equivalent fluid layer
    with complex, frequency-dependent density and wavenumber.

    The upper surface of the material is located at
    :math:`z=0`, and the rigid backing is located at
    :math:`z=-d`, where :math:`d` is the layer thickness.

    The formulation accounts for the non-local reaction of
    the material through the dependence of the integrand
    on the horizontal wavenumber.

    The geometrical parameters, acoustic field attributes
    and auxiliary methods are inherited from ``LRInfSph``.

    See Also
    --------
    LRInfSph
    """

    def __init__(self, controls, material, source, receivers):
        r"""
        Initialize the non-locally reacting sound field model.

        Initialize the inherited attributes and calculate the
        material parameters required by the numerical integration.

        The density and wavenumber ratios are defined as

        .. math::

            m = \frac{\rho_0}{\rho_p},

        .. math::

            n = \frac{k_p}{k_0},

        where :math:`\rho_p` and :math:`k_p` are the complex
        equivalent density and characteristic wavenumber of
        the material, respectively.
        """

        super().__init__(controls, material, source, receivers)

        self.thickness = material.thickness
        self.m = controls.rho0 / material.rhop
        self.n = material.kp / controls.k0

    def integrand_p_nlr(self, s, k, m, n, r, zr):
        r"""
        Evaluate the pressure integrand for a non-locally
        reacting material layer over a rigid backing.

        Parameters
        ----------
        s : float
            Dimensionless horizontal wavenumber.
        k : float
            Acoustic wavenumber in air, in rad/m.
        m : complex
            Density ratio between air and the material.
        n : complex
            Wavenumber ratio between the material and air.
        r : float
            Horizontal distance between the source and receiver,
            in meters.
        zr : float
            Receiver height above the material surface, in meters.

        Returns
        -------
        fs : complex
            Complex value of the pressure integrand.

        Notes
        -----
        The dimensionless horizontal wavenumber is defined as

        .. math::

            s = \frac{k_r}{k},

        where :math:`k_r` is the radial wavenumber.

        The pressure integrand is given by

        .. math::

            f_p(s) =
            \frac{2ks J_0(ksr)e^{-ka(h_s+z_r)}}
            {a + mb\tanh(kdb)},

        with

        .. math::

            a = \sqrt{s^2-1},

        .. math::

            b = \sqrt{s^2-n^2},

        where :math:`J_0` is the Bessel function of the first
        kind of order zero, :math:`h_s` is the source height
        and :math:`d` is the material layer thickness.

        See Also
        --------
        integrand_uz_nlr
        predict_p_spk
        """

        a = np.sqrt(s**2 - 1 + 0j)
        b = np.sqrt(s**2 - n**2 + 0j)
        num = (2 * k * s * scipy.special.jv(0, k*s*r) * np.exp(-k*a*(self.hs + zr)))
        den = a + m*b*np.tanh(k*self.thickness*b)
        return num / den

    def integrand_uz_nlr(self, s, k, m, n, r, zr):
        r"""
        Evaluate the vertical particle velocity integrand for
        a non-locally reacting material layer.

        Parameters
        ----------
        s : float
            Dimensionless horizontal wavenumber.
        k : float
            Acoustic wavenumber in air, in rad/m.
        m : complex
            Density ratio between air and the material.
        n : complex
            Wavenumber ratio between the material and air.
        r : float
            Horizontal distance between the source and receiver,
            in meters.
        zr : float
            Receiver height above the material surface, in meters.

        Returns
        -------
        fs : complex
            Complex value of the vertical particle velocity integrand.

        Notes
        -----
        The velocity integrand is obtained from the pressure
        integrand as

        .. math::

            f_u(s) = a f_p(s),

        where

        .. math::

            a = \sqrt{s^2-1}.

        See Also
        --------
        integrand_p_nlr
        predict_uz_spk
        """

        a = np.sqrt(s**2 - 1 + 0j)
        return a * self.integrand_p_nlr(s, k, m, n, r, zr)

    def _integrate_nlr(self, integrand, upper_int_limit):
        """
        Perform numerical integration of a complex-valued integrand.

        Parameters
        ----------
        integrand : callable
            Complex-valued function of the dimensionless
            horizontal wavenumber.
        upper_int_limit : float
            Dimensionless upper integration limit.

        Returns
        -------
        integral : complex
            Complex result of the numerical integration.

        Notes
        -----
        The real and imaginary parts are integrated separately
        using ``scipy.integrate.quad``.

        The integration breakpoint s = 1 is explicitly supplied
        when it lies within the integration domain, accounting
        for the transition between propagating and evanescent
        wave components in air.

        The maximum number of integration subintervals is 200.
        """

        points = [1.0] if upper_int_limit > 1.0 else None

        I_real = scipy.integrate.quad(lambda s: np.real(integrand(s)),
                                      0.0, upper_int_limit,
                                      points=points, limit=200)[0]

        I_imag = scipy.integrate.quad(lambda s: np.imag(integrand(s)),
                                      0.0, upper_int_limit,
                                      points=points, limit=200)[0]

        return I_real + 1j*I_imag

    def predict_p_spk(self, upper_int_limit=20):
        r"""
        Predict sound pressure spectra above a non-locally
        reacting material layer.

        Calculate the complex sound pressure at all receiver
        positions and frequencies by numerical integration
        in the horizontal wavenumber domain.

        Parameters
        ----------
        upper_int_limit : float, default=20
            Dimensionless upper integration limit used to
            approximate the integral over the semi-infinite domain.

        Notes
        -----
        The sound pressure is calculated as

        .. math::

            p = \frac{e^{-jkD_1}}{D_1}
            - \frac{e^{-jkD_2}}{D_2}
            + I_p,

        where :math:`D_1` and :math:`D_2` are the distances to
        the real and geometrical image sources, respectively,
        and

        .. math::

            I_p = \int_0^\infty f_p(s)\,ds.

        The integral is evaluated numerically up to
        ``upper_int_limit``.

        The results are stored in the attribute ``pres_mtx``,
        with shape (N_rec, N_freq).

        See Also
        --------
        integrand_p_nlr
        predict_uz_spk
        """

        n_rec = self.receivers.coord.shape[0]
        n_freq = len(self.controls.k0)

        self.pres_mtx = np.zeros((n_rec, n_freq), dtype=complex)

        bar = tqdm(total=n_rec*n_freq, desc='Calculating pressure spectra (NLR)')

        for jf, k0 in enumerate(self.controls.k0):

            m = self.m[jf]
            n = self.n[jf]

            for jrec in range(n_rec):
                r = self.r[jrec]
                zr = self.zr[jrec]
                r1 = self.r1[jrec]
                r2 = self.r2[jrec]

                integrand = lambda s: self.integrand_p_nlr(
                    s, k0, m, n, r, zr)

                I_nlr = self._integrate_nlr(integrand, upper_int_limit)

                self.pres_mtx[jrec, jf] = (
                    np.exp(-1j*k0*r1) / r1 - np.exp(-1j*k0*r2) / r2
                    + I_nlr)
                bar.update(1)
        bar.close()

    def predict_uz_spk(self, upper_int_limit=20):
        r"""
        Predict vertical particle velocity spectra above a
        non-locally reacting material layer.

        Calculate the complex normalized vertical particle
        velocity at all receiver positions and frequencies
        by numerical integration in the horizontal wavenumber
        domain.

        Parameters
        ----------
        upper_int_limit : float, default=20
            Dimensionless upper integration limit used to
            approximate the integral over the semi-infinite domain.

        Notes
        -----
        The normalized vertical particle velocity is calculated as

        .. math::

            \tilde{u}_z = u_1 + u_2 + j I_u,

        where

        .. math::

            u_1 = \frac{e^{-jkD_1}}{D_1}
            \left(1+\frac{1}{jkD_1}\right)
            \frac{h_s-z_r}{D_1},

        .. math::

            u_2 = \frac{e^{-jkD_2}}{D_2}
            \left(1+\frac{1}{jkD_2}\right)
            \frac{h_s+z_r}{D_2},

        and

        .. math::

            I_u = \int_0^\infty f_u(s)\,ds.

        The integral is evaluated numerically up to
        ``upper_int_limit``.

        The adopted velocity convention is

        .. math::

            \tilde{u}_z = -\rho_0 c_0 u_z.

        The results are stored in the attribute ``uz_mtx``,
        with shape (N_rec, N_freq).

        See Also
        --------
        integrand_uz_nlr
        predict_p_spk
        compute_impedance
        """

        n_rec = self.receivers.coord.shape[0]
        n_freq = len(self.controls.k0)
        self.uz_mtx = np.zeros((n_rec, n_freq), dtype=complex)
        bar = tqdm(total=n_rec*n_freq, desc='Calculating velocity spectra (NLR)')
        for jf, k0 in enumerate(self.controls.k0):
            m = self.m[jf]
            n = self.n[jf]
            for jrec in range(n_rec):
                r = self.r[jrec]
                zr = self.zr[jrec]
                r1 = self.r1[jrec]
                r2 = self.r2[jrec]
                
                integrand = lambda s: self.integrand_uz_nlr(
                    s, k0, m, n, r, zr)

                I_nlr = self._integrate_nlr(integrand, upper_int_limit)

                uz1 = (np.exp(-1j*k0*r1) / r1 * (1 + 1/(1j*k0*r1)) * (self.hs - zr) / r1)
                uz2 = (np.exp(-1j*k0*r2) / r2 * (1 + 1/(1j*k0*r2)) * (self.hs + zr) / r2)
                self.uz_mtx[jrec, jf] = (uz1 + uz2 + 1j*I_nlr)
                bar.update(1)
        bar.close()

    def plot_scene(self, xlims=(-1, 1), ylims=(-1, 1), zlims=(0, 1)):
        """
        Plot the source-receiver configuration above a non-locally
        reacting material layer over a rigid backing.

        The scene includes the sound source, receiver array,
        material layer and rigid backing.

        Parameters
        ----------
        xlims : tuple, default=(-1, 1)
            Limits of the x-axis, in meters.
        ylims : tuple, default=(-1, 1)
            Limits of the y-axis, in meters.
        zlims : tuple, default=(0, 1)
            Limits of the z-axis, in meters.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the acoustic scene.
        ax : mpl_toolkits.mplot3d.axes3d.Axes3D
            Three-dimensional axes containing the acoustic scene.

        Notes
        -----
        The upper surface of the material layer is located at
        z = 0, and the rigid backing is located at
        z = -thickness.

        The horizontal dimensions of the displayed material layer
        are used for visualization purposes only. The numerical
        model assumes an infinite layer.

        See Also
        --------
        pyacoucore.plotting.plot_sr
        pyacoucore.plotting.plot_flat_sample
        pyacoucore.plotting.plot_sample_box
        """

        fig, ax = plot_sr(self.source.coord, self.receivers.coord,
                        figsize=(8, 6), xlims=xlims, ylims=ylims, 
                        zlims=(-self.thickness, zlims[1]),
                        elev=20, azim=-55, source_size=150, receiver_size=15,
                        legend=True)
        xmax = np.amax(np.asarray(xlims))
        ymax = np.amax(np.asarray(ylims))
        plot_flat_sample(ax, x_len = 2*xmax, y_len = 2*ymax, z=-self.thickness,
                         color='k', edgecolor='k', linestyle='-', alpha=0.3)
        plot_sample_box(ax, x_len=2*xmax, y_len=2*ymax,
            thickness=self.thickness, z_top=0.0, color='lightsteelblue', linestyle='--',
            alpha=0.7)
        ax.set_title('Infinite porous layer over rigid backing')
        ax.set_box_aspect([
            np.ptp(ax.get_xlim()),
            np.ptp(ax.get_ylim()),
            np.ptp(ax.get_zlim())
        ])
        fig.tight_layout()
        return fig, ax
