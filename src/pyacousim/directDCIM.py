# -*- coding: utf-8 -*-
r"""
Direct discrete complex image method (dDCIM).

This module implements the direct discrete complex image method
for sound field prediction above locally and non-locally reacting
surfaces.

The method approximates the spectral reflection coefficient by
a series of complex exponentials using the Matrix Pencil Method
(MPM). The reflected sound field is subsequently evaluated as a
superposition of spherical waves radiated by complex image sources.

The implementation is based on the formulation presented by
Eser et al. (2021), DOI: 10.1121/10.0007065.
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from pyacoucore import utils
from pyacoucore.plotting import plot_spk_all_recs

class dDCIM:
    r"""
    Sound field prediction using the direct discrete complex
    image method (dDCIM).

    The class computes the sound pressure radiated by a monopole
    source above a partially reflecting plane of infinite lateral
    extent. Two material configurations are considered:

    - Locally reacting (LR) surfaces, described by their normalized
      surface acoustic admittance.
    - Non-locally reacting (NLR) porous layers of finite thickness
      over a rigid backing, described by their characteristic
      wave number and dynamic density.

    The spectral reflection coefficient is approximated by a
    series of complex exponentials using the Matrix Pencil Method.
    This allows the reflected sound field to be evaluated without
    direct numerical integration of the Sommerfeld integral.

    Attributes
    ----------
    controls : ControlsAir
        Air properties and frequency discretization.
    material : PorousAbsorber
        Acoustic properties of the porous material.
    source : Source
        Sound source coordinates. The first source position
        is used in the calculation.
    receivers : Receiver
        Receiver array coordinates.
    T0 : float
        End parameter of the modified sampling path.
    dt : float
        Nominal sampling interval along the sampling path.
    tol : float
        Relative tolerance for singular value truncation in
        the Matrix Pencil Method.
    gamma : float
        Scaling parameter of the modified sampling path.
    pencil_parameter : int
        Pencil parameter used in the Matrix Pencil Method.
    sampling_path : numpy.ndarray
        Real-valued sampling variable along the modified path,
        with shape (M,).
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
    pres_mtx : numpy.ndarray
        Complex sound pressure spectra at all receivers,
        with shape (N_rec, N_freq). Available after sound
        pressure spectra have been computed.
    uz_mtx : numpy.ndarray, shape (N_rec, N_freq)
        Complex normalized vertical particle velocity spectra.
        Each row corresponds to a receiver and each column to
        a frequency. The adopted convention is
    z_mtx : numpy.ndarray, shape (N_rec, N_freq)
        Complex normalized acoustic impedance at all receiver
        positions and frequencies. Each row corresponds to a
        receiver and each column to a frequency.
        Available after calling ``compute_impedance`` or
        ``add_noise`` when particle velocity data are available.

        .. math::

            \\tilde{u}_z = -\\rho_0 c_0 u_z.

        Available after calling a spectral particle velocity
        prediction method.

    Notes
    -----
    The material surface is located at z = 0, with the source
    and receivers located in the upper half-space.

    The implementation adopts the harmonic time convention
    :math:`e^{j\omega t}`.

    The sound pressure is evaluated as

    .. math::

        p(\mathbf{r}, \mathbf{r}_s) =
        \frac{e^{-jk_0 D_1}}{D_1}
        + \sum_{n=1}^{N}
        a_n \frac{e^{-jk_0 D_n}}{D_n},

    where :math:`D_1` is the distance between the real source
    and the receiver, and :math:`D_n` is the complex distance
    between the n-th complex image source and the receiver.

    The coefficients :math:`a_n` and the complex image
    parameters :math:`b_n` are obtained from the exponential
    approximation of the spectral reflection coefficient.

    The complex distances are given by

    .. math::

        D_n = \sqrt{r^2 + (z_s + z_r + j b_n)^2}.

    The formulation uses unit source strength under the adopted
    Green's function normalization.

    The theoretical background is described in Eser et al.
    [Eser2021DCIM]_.

    References
    ----------
    .. [Eser2021DCIM] M. Eser, C. Gurbuz, E. Brandao and
       S. Marburg, "Direct discrete complex image method for
       sound field evaluation above a non-locally reacting
       layer," Journal of the Acoustical Society of America,
       vol. 150, no. 5, pp. 3509-3520, 2021.
       https://doi.org/10.1121/10.0007065
    """
    def __init__(self, controls=None, material=None,
             source=None, receivers=None, 
             T0=7.5, dt=0.1, tol=1e-6, gamma=1.0):
        """
        Initialize the direct DCIM sound field model.

        Parameters
        ----------
        controls : ControlsAir
            Air properties and frequency discretization.
        material : PorousAbsorber, optional
            Acoustic properties of the porous material.
            Required for broadband pressure prediction methods.
        source : Source
            Sound source coordinates.
        receivers : Receiver
            Receiver array coordinates.
        T0 : float, optional
            End parameter of the modified sampling path.
            Default is 7.5.
        dt : float, optional
            Nominal sampling interval along the sampling path.
            Default is 0.1.
        tol : float, optional
            Relative tolerance for SVD truncation in the
            Matrix Pencil Method. Default is 1e-6.
        gamma : float, optional
            Scaling parameter of the modified sampling path.
            Default is 1.0.
        """
        self.controls = controls
        self.material = material
        self.receivers = receivers
        self.source = source
        self.T0 = T0
        self.dt = dt
        self.tol = tol
        self.gamma = gamma
        
        self.get_pencil_parameter()
        self.get_modified_sampling_path()
        self.r, self.hs, self.zr, self.r1, self.r2 = self.get_rec_parameters()

    def get_pencil_parameter(self):
        r"""
        Calculate the pencil parameter for the Matrix Pencil Method.

        The pencil parameter determines the dimensions of the
        Hankel matrix constructed from the sampled reflection
        coefficient.

        Notes
        -----
        The pencil parameter is calculated as

        .. math::

            L = \left\lfloor
            \frac{T_0}{2\gamma\Delta t}-1
            \right\rfloor,

        following the choice of approximately half the number
        of samples, as adopted by Eser et al. (2021).

        The result is stored in the attribute ``pencil_parameter``.
        """ 
        self.pencil_parameter = int((self.T0 / (self.gamma * self.dt)) / 2 - 1)

    def get_modified_sampling_path(self):
        r"""
        Generate the real-valued sampling variable for the
        modified sampling path.

        Uniformly spaced samples are generated over the interval

        .. math::

            0 \leq t \leq \frac{T_0}{\gamma}.

        The number of samples is determined by ``T0``, ``gamma``
        and the nominal sampling interval ``dt``.

        Notes
        -----
        The actual sampling interval is determined by the
        spacing between consecutive samples and may differ
        slightly from ``dt``.

        The result is stored in the attribute ``sampling_path``.
        """
        self.sampling_path = np.linspace(0, self.T0 / self.gamma, 
                                            int(self.T0 / (self.gamma * self.dt)))
    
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
    
    def get_vertical_wavenum(self, k):
        r"""
        Calculate the vertical wave number along the modified
        sampling path of the direct DCIM.

        Parameters
        ----------
        k : float
            Intrinsic wave number in air, in rad/m.

        Returns
        -------
        kz : numpy.ndarray
            Complex vertical wave numbers along the modified
            sampling path, in rad/m, with shape (M,), where M
            is the number of samples.

        Notes
        -----
        The vertical wave number is calculated as

        .. math::

            k_{z,0}(t) = \gamma k_0 (jt-1),

        where :math:`\gamma` is the scaling parameter and
        :math:`t` is the real-valued sampling variable.

        The sampling path corresponds to the modified path
        introduced in Eq. (11) of Eser et al. (2021), adapted
        to the harmonic convention of this implementation.
        """
        kz = self.gamma * k * (1j*self.sampling_path-1.0)
        return kz
    
    def get_vertical_wavenum2(self, k):
        r"""
        Calculate the vertical wave number along the traditional
        DCIM sampling path.

        Parameters
        ----------
        k : float
            Intrinsic wave number in air, in rad/m.

        Returns
        -------
        kz : numpy.ndarray
            Complex vertical wave numbers along the sampling
            path, in rad/m, with shape (M,), where M is the
            number of samples.

        Notes
        -----
        The vertical wave number is calculated as

        .. math::

            k_{z,0}(t) = k_0
            \left(jt+1-\frac{t}{T_0}\right).

        This expression corresponds to the traditional DCIM
        sampling path described in Eq. (10) of Eser et al. (2021).

        This method is used by ``sample_exp_q``.
        """
        kz = k * (1j*self.sampling_path+(1.0-self.sampling_path/self.T0))
        return kz

    def sample_exp_q(self, k, q):
        r"""
        Sample the exponential kernel of Di and Gilbert's
        Laplace transform formulation.

        This method is intended for investigating the approximation
        of the exponential kernel using the Matrix Pencil Method
        (MPM), in analogy with the approximation of the spectral
        reflection coefficient in the DCIM.

        Parameters
        ----------
        k : float
            Intrinsic wave number in air, in rad/m.
        q : float or complex
            Laplace transform integration variable, in meters.

        Returns
        -------
        expon : numpy.ndarray
            Complex samples of the exponential kernel along the
            traditional DCIM sampling path, with shape (M,).

        Notes
        -----
        The sampled exponential kernel is given by

        .. math::

            F(k_{z,0}, q) = \exp(-k_{z,0} q),

        where :math:`k_{z,0}` is the complex vertical wave number
        evaluated along the traditional DCIM sampling path.

        The resulting samples can be passed to the Matrix Pencil
        Method to investigate the recovery of the exponential
        coefficients.

        This method is exploratory and is not required for the
        standard direct DCIM sound field prediction.
        """
        # get Kz0 (vertical wave-number above layer)
        kz0 = self.get_vertical_wavenum2(k = k)
        expon = np.exp(-kz0 * q)
        return expon
    
    def sample_Vp_lr(self, k, beta):
        r"""
        Sample the reflection coefficient of a locally reacting
        surface along the modified DCIM sampling path.

        The surface is characterized by a normalized acoustic
        admittance that is independent of the angle of incidence.

        Parameters
        ----------
        k : float
            Intrinsic wave number in air, in rad/m.
        beta : complex
            Normalized surface acoustic admittance (dimensionless),
            defined as the ratio between the characteristic impedance
            of air and the surface acoustic impedance.

        Returns
        -------
        Vp_sampled : numpy.ndarray
            Complex reflection coefficient sampled along the
            modified DCIM sampling path, with shape (M,).

        Notes
        -----
        The normalized surface acoustic admittance is defined as

        .. math::

            \beta = \frac{\rho_0 c_0}{Z_s}.

        The spectral reflection coefficient is calculated as

        .. math::

            V_p(k_{z,0}) =
            \frac{-k_{z,0}-k_0\beta}
                {-k_{z,0}+k_0\beta},

        where :math:`k_{z,0}` is the complex vertical wave number
        evaluated along the modified sampling path.

        The resulting samples are used by the Matrix Pencil Method
        to determine the amplitudes and locations of the complex
        image sources.

        See Also
        --------
        sample_Vp_nlr_layer
            Reflection coefficient sampling for a non-locally
            reacting porous layer.
        get_vertical_wavenum
            Vertical wave numbers along the modified sampling path.
        """
        # get Kz0 (vertical wave-number above layer)
        kz0 = self.get_vertical_wavenum(k = k)
        num = -kz0 - k*beta
        den = -kz0 + k*beta
        Vp_sampled = num / den
        return Vp_sampled
    
    def sample_Vp_nlr_layer(self, k, k_p, rho_p, t_p):
        r"""
        Sample the reflection coefficient of a non-locally reacting
        porous layer over a rigid backing.

        The porous layer is assumed to be homogeneous, of finite
        thickness and infinite lateral extent. Its acoustic behavior
        is described by an equivalent fluid model.

        Parameters
        ----------
        k : float
            Intrinsic wave number in air, in rad/m.
        k_p : complex
            Intrinsic wave number of the porous medium, in rad/m.
        rho_p : complex
            Dynamic density of the porous medium, in kg/m^3.
        t_p : float
            Thickness of the porous layer, in meters.

        Returns
        -------
        Vp_sampled : numpy.ndarray
            Complex reflection coefficient sampled along the
            modified DCIM sampling path, with shape (M,).

        Notes
        -----
        The vertical wave number inside the porous layer is
        calculated from the conservation of the radial wave number:

        .. math::

            k_{z,p} = \sqrt{k_p^2-k_0^2+k_{z,0}^2},

        where :math:`k_{z,0}` is the complex vertical wave number
        in air along the modified sampling path.

        The spectral reflection coefficient of the rigid-backed
        porous layer is calculated as

        .. math::

            V_p(k_{z,0}) =
            \frac{
                \dfrac{j k_{z,0}}{\rho_0}
                - \dfrac{k_{z,p}}{\rho_p}\tan(k_{z,p}t_p)
            }{
                \dfrac{j k_{z,0}}{\rho_0}
                + \dfrac{k_{z,p}}{\rho_p}\tan(k_{z,p}t_p)
            },

        where :math:`\rho_0` is the density of air.

        This expression corresponds to Eq. (5) of Eser et al.
        (2021), with the wave number convention adopted in
        this implementation.

        Unlike the locally reacting formulation, the reflection
        coefficient accounts for sound propagation within the
        porous layer and its non-local reaction behavior.

        The resulting samples are used by the Matrix Pencil Method
        to determine the amplitudes and locations of the complex
        image sources.

        See Also
        --------
        sample_Vp_lr
            Reflection coefficient sampling for a locally
            reacting surface.
        get_vertical_wavenum
            Vertical wave numbers along the modified sampling path.
        """
        # get Kz0 (vertical wave-number above layer)
        kz0 = self.get_vertical_wavenum(k = k)
        # compute kza (vertical wave-number inside the layer)  
        kz1 = np.sqrt(k_p**2 - k**2 + kz0**2)
        # kz1 = np.sqrt(k_p**2 - k**2)
        num = (1j * kz0 / self.controls.rho0) - (kz1 / rho_p) * np.tan(kz1 * t_p)
        den = (1j * kz0 / self.controls.rho0) + (kz1 / rho_p) * np.tan(kz1 * t_p)
        #print("kp {} / rhop {}".format(k_p, rho_p))
        # print(den)
        Vp_sampled = num / den
        return Vp_sampled
    
    def compute_AnBn(self, Vp_sampled):
        r"""
        Estimate the exponential expansion coefficients using
        the Matrix Pencil Method (MPM).

        Parameters
        ----------
        Vp_sampled : numpy.ndarray
            Complex reflection coefficient sampled along the
            modified DCIM sampling path, with shape (M,).

        Returns
        -------
        An : numpy.ndarray
            Complex amplitudes in the transformed space,
            with shape (N,).
        Bn : numpy.ndarray
            Complex exponential coefficients in the transformed
            space, with shape (N,).

        Notes
        -----
        The sampled reflection coefficient is approximated as

        .. math::

            V_p(t) \approx \sum_{n=1}^{N} A_n e^{B_n t},

        where :math:`t` is the real-valued sampling variable and
        :math:`N` is the number of retained exponential terms.

        The number of terms is determined by the singular value
        truncation tolerance ``tol``.

        The Matrix Pencil Method is implemented in
        :func:`pyacoucore.utils.MPM`.

        See Also
        --------
        compute_anbn
            Transform the exponential expansion coefficients
            into complex image coefficients.
        """
        An, Bn = utils.MPM(samp = Vp_sampled, L = self.pencil_parameter, 
                           Ts = self.sampling_path[1] - self.sampling_path[0], 
                           tol = self.tol)
        return An, Bn
    
    def compute_anbn(self, An, Bn, k):
        r"""
        Transform the exponential expansion coefficients into
        complex image source coefficients.

        Parameters
        ----------
        An : numpy.ndarray
            Complex amplitudes in the transformed space,
            with shape (N,).
        Bn : numpy.ndarray
            Complex exponential coefficients in the transformed
            space, with shape (N,).
        k : float
            Intrinsic wave number in air, in rad/m.

        Returns
        -------
        an : numpy.ndarray
            Complex image source amplitudes (dimensionless),
            with shape (N,).
        bn : numpy.ndarray
            Complex image location parameters, in meters,
            with shape (N,).

        Notes
        -----
        The transformation is given by

        .. math::

            a_n = A_n e^{-jB_n},

        .. math::

            b_n = \frac{jB_n}{\gamma k_0},

        where :math:`\gamma` is the scaling parameter of the
        modified sampling path.

        The resulting coefficients describe the amplitudes
        and complex spatial displacements of the image sources.

        The coefficients are independent of the source and
        receiver positions.

        See Also
        --------
        compute_AnBn
            Estimate the exponential expansion coefficients
            using the Matrix Pencil Method.
        get_cplx_rec_parameters
            Calculate the complex image-receiver distances.
        """
        an = An * np.exp(-1j * Bn)
        bn = (1j * Bn) / (self.gamma * k)
        return an, bn
    
    def kernel_p(self, k, r):
        r"""
        Evaluate the spherical wave pressure kernel.

        Parameters
        ----------
        k : float
            Intrinsic wave number in air, in rad/m.
        r : float, complex or numpy.ndarray
            Real or complex propagation distances, in meters.

        Returns
        -------
        iq : complex or numpy.ndarray
            Complex pressure kernel evaluated at the supplied
            propagation distances.

        Notes
        -----
        The pressure kernel is defined as

        .. math::

            G(k_0,r) = \frac{e^{-jk_0r}}{r}.

        The expression follows the harmonic time convention
        :math:`e^{j\omega t}` and can be evaluated for both
        real and complex image source distances.

        The kernel does not include the source strength or
        the normalization factor :math:`1/(4\pi)`.
        """
        iq = (np.exp(-1j * k * r)) / r
        return iq

    def kernel_uz(self, k, r, dz):
        """
        Evaluate the normalized vertical particle velocity kernel.

        The kernel is obtained by analytically differentiating
        the spherical wave pressure kernel with respect to the
        receiver height.

        Parameters
        ----------
        k : float
            Acoustic wavenumber in air, in rad/m.
        r : float, complex or numpy.ndarray
            Distance between the real or complex source and
            the receiver, in meters.
        dz : float, complex or numpy.ndarray
            Vertical coordinate of the source minus the vertical
            coordinate of the receiver, in meters.

        Returns
        -------
        uz : complex or numpy.ndarray
            Normalized vertical particle velocity kernel.

        Notes
        -----
        The kernel is defined as

        .. math::

            G_u(k,r,\\Delta z) =
            \\frac{e^{-jkr}}{r}
            \\left(1 + \\frac{1}{jkr}\\right)
            \\frac{\\Delta z}{r}.

        The adopted convention corresponds to normalized particle
        velocity directed towards the sample.
        """
        iq = self.kernel_p(k, r) * (1 + 1/(1j*k*r)) * dz/r
        return iq

    def get_cplx_rec_parameters(self, bn):
        r"""
        Calculate the complex distances between the image
        sources and all receivers.

        Parameters
        ----------
        bn : numpy.ndarray
            Complex image location parameters, in meters,
            with shape (N,).

        Returns
        -------
        dn : numpy.ndarray
            Complex image-receiver distances, in meters,
            with shape (N_rec, N), where N_rec is the number
            of receivers and N is the number of complex
            image sources.

        Notes
        -----
        The complex distance between the n-th image source
        and a receiver is calculated as

        .. math::

            D_n = \sqrt{r^2+(z_s+z_r+jb_n)^2}.

        Each row of the returned matrix corresponds to a
        receiver and each column to a complex image source.

        NumPy broadcasting is used to evaluate the distances
        without explicitly replicating the input arrays.
        """
        dn = np.sqrt(self.r[:, None]**2
            + (self.hs + self.zr[:, None] + 1j * bn[None, :])**2)
        return dn
    
    def predict_p(self, k, Vp_sampled):
        r"""
        Predict the sound pressure at all receivers using the
        direct discrete complex image method.

        Parameters
        ----------
        k : float
            Intrinsic wave number in air, in rad/m.
        Vp_sampled : numpy.ndarray
            Complex reflection coefficient sampled along the
            modified DCIM sampling path, with shape (M,).

        Returns
        -------
        pres : numpy.ndarray
            Complex sound pressure at all receivers at a single
            frequency, with shape (N_rec,).

        Notes
        -----
        The sampled reflection coefficient is approximated by
        a series of complex exponentials using the Matrix Pencil
        Method. The exponential coefficients are subsequently
        transformed into complex image source coefficients.

        The total sound pressure is calculated as the
        superposition of the direct and reflected sound fields:

        .. math::

            p = p_{\mathrm{dir}} + p_{\mathrm{ref}},

        where

        .. math::

            p_{\mathrm{dir}} = \frac{e^{-jk_0D_1}}{D_1},

        and

        .. math::

            p_{\mathrm{ref}} =
            \sum_{n=1}^{N} a_n \frac{e^{-jk_0D_n}}{D_n}.

        Here, :math:`D_1` is the distance between the real source
        and the receiver, :math:`D_n` is the complex distance
        to the n-th image source, and :math:`a_n` is its
        corresponding complex amplitude.

        The pressure kernel matrix has shape (N_rec, N),
        allowing the reflected sound field to be evaluated
        simultaneously at all receivers by matrix-vector
        multiplication.

        The result follows the normalization adopted by
        ``kernel_p``, without explicit source strength scaling.

        See Also
        --------
        compute_AnBn
            Estimate the exponential expansion coefficients.
        compute_anbn
            Transform the exponential coefficients into complex
            image source coefficients.
        get_cplx_rec_parameters
            Calculate the complex image-receiver distances.
        predict_p_lr
            Predict the sound pressure above a locally reacting
            surface.
        predict_p_nlr_layer
            Predict the sound pressure above a non-locally
            reacting porous layer.
        """
        # Compute source amplitudes
        An, Bn = self.compute_AnBn(Vp_sampled = Vp_sampled)
        an, bn = self.compute_anbn(An, Bn, k = k)
        dn = self.get_cplx_rec_parameters(bn)
        # Compute sound pressure for all receivers  
        g_mtx = self.kernel_p(k, dn)
        pcim = g_mtx @ an
        pres = self.kernel_p(k, self.r1) + pcim
        return pres

    def predict_uz(self, k, Vp_sampled):
        """
        Predict the normalized vertical particle velocity.

        The complex image amplitudes and locations are obtained
        from the sampled reflection coefficient using the Matrix
        Pencil Method. The particle velocity is calculated by
        superposing the contributions of the real source and
        the complex image sources.

        This method is independent of the material configuration.

        Parameters
        ----------
        k : float
            Acoustic wavenumber in air, in rad/m.
        Vp_sampled : numpy.ndarray
            Complex reflection coefficient sampled along the
            modified integration path.

        Returns
        -------
        uz : numpy.ndarray, shape (N_rec,)
            Complex normalized vertical particle velocity at
            all receiver positions.

        See Also
        --------
        predict_p
        kernel_uz
        compute_AnBn
        compute_anbn
        """

        # Compute complex image amplitudes and positions
        An, Bn = self.compute_AnBn(Vp_sampled)
        an, bn = self.compute_anbn(An, Bn, k)
        # Complex image distances
        dn = self.get_cplx_rec_parameters(bn)
        # Vertical distances to the complex images
        dz_n = -(self.hs + self.zr[:, None] + 1j*bn[None, :])
        # Particle velocity from complex images
        g_mtx = self.kernel_uz(k, dn, dz_n)
        uz_cim = g_mtx @ an

        # Particle velocity from the real source
        uz_direct = self.kernel_uz(
            k, self.r1, self.hs - self.zr
        )
        return uz_direct + uz_cim
    
    def predict_p_lr(self, k, beta):
        """
        Predict the sound pressure above a locally reacting
        surface at a single frequency.

        Parameters
        ----------
        k : float
            Intrinsic wave number in air, in rad/m.
        beta : complex
            Normalized surface acoustic admittance (dimensionless).

        Returns
        -------
        pres : numpy.ndarray
            Complex sound pressure at all receivers,
            with shape (N_rec,).

        Notes
        -----
        The spectral reflection coefficient is sampled along
        the modified DCIM sampling path and used to calculate
        the direct and reflected sound fields.

        See Also
        --------
        sample_Vp_lr
            Sample the locally reacting reflection coefficient.
        predict_p
            Evaluate the sound pressure using the direct DCIM.
        """
        # Sample Vp
        Vp_sampled = self.sample_Vp_lr(k = k, beta = beta)
        # Compute pressure
        pres = self.predict_p(k, Vp_sampled)
        return pres

    def predict_uz_lr(self, k, beta):
        """
        Predict particle velocity above a locally reacting surface.

        Calculate the normalized vertical particle velocity at
        all receiver positions for a single frequency.

        Parameters
        ----------
        k : float
            Acoustic wavenumber in air, in rad/m.
        beta : complex
            Normalized surface admittance of the material.

        Returns
        -------
        uz : numpy.ndarray, shape (N_rec,)
            Complex normalized vertical particle velocity at
            all receiver positions.

        See Also
        --------
        predict_p_lr
        predict_uz
        sample_Vp_lr
        """
        # Sample Vp
        Vp_sampled = self.sample_Vp_lr(k=k, beta=beta)
        # Compute z-velocity
        uz = self.predict_uz(k, Vp_sampled)
        return uz
    
    def predict_p_spk_lr(self):
        r"""
        Calculate the sound pressure spectra above a locally
        reacting surface at all receivers.

        The pressure is evaluated at each frequency defined
        in the ``controls`` object, using the normalized
        surface acoustic admittance of the material.

        Notes
        -----
        The normalized surface acoustic admittance is calculated
        at each frequency as

        .. math::

            \beta(f) = \frac{\rho_0 c_0}{Z_s(f)}.

        The surface impedance must have been previously
        calculated in the ``material`` object.

        The resulting complex pressure spectra are stored in
        the attribute ``pres_mtx``, with shape (N_rec, N_freq).

        See Also
        --------
        predict_p_lr
            Predict the sound pressure at a single frequency.
        predict_p_spk_nlr_layer
            Calculate the pressure spectra above a non-locally
            reacting porous layer.
        """
        # Initalize pressure matrix
        self.pres_mtx = np.zeros((self.receivers.coord.shape[0], 
                             len(self.controls.k0)), dtype = complex)
        # Initialize bar
        bar = tqdm(total=len(self.controls.k0),
                   desc='Calculating pressure spectra', ascii=False)
        
        # Freq loop
        for jk, k0 in enumerate(self.controls.k0):
            beta = (self.controls.rho0 * self.controls.c0)/self.material.Zs[0, jk]
            self.pres_mtx[:, jk] = self.predict_p_lr(k = k0,
                                                     beta = beta)
            bar.update(1)
        bar.close()

    def predict_uz_spk_lr(self):
        """
        Predict particle velocity spectra above a locally reacting surface.

        Calculate the normalized vertical particle velocity at
        all receiver positions and frequencies using the
        material's normal-incidence surface impedance.

        The results are stored in the attribute ``uz_mtx``,
        with shape (N_rec, N_freq). Each row corresponds to a
        receiver and each column to a frequency.

        Notes
        -----
        The material's surface impedance must have been
        calculated before calling this method.

        See Also
        --------
        predict_uz_lr
        predict_p_spk_lr
        """

        self.uz_mtx = np.zeros((self.receivers.coord.shape[0],
                                len(self.controls.k0)), dtype=complex)
        bar = tqdm(total=len(self.controls.k0), desc='Calculating velocity spectra (LR)',
                   ascii=False)
        for jk, k0 in enumerate(self.controls.k0):
            beta = (self.controls.rho0 * self.controls.c0/ self.material.Zs[0, jk])
            self.uz_mtx[:, jk] = self.predict_uz_lr(k=k0, beta=beta)
            bar.update(1)
        bar.close()
    
    def predict_p_nlr_layer(self, k, k_p, rho_p, t_p):
        """
        Predict the sound pressure above a non-locally reacting
        porous layer over a rigid backing at a single frequency.

        Parameters
        ----------
        k : float
            Intrinsic wave number in air, in rad/m.
        k_p : complex
            Intrinsic wave number of the porous medium, in rad/m.
        rho_p : complex
            Dynamic density of the porous medium, in kg/m^3.
        t_p : float
            Thickness of the porous layer, in meters.

        Returns
        -------
        pres : numpy.ndarray
            Complex sound pressure at all receivers,
            with shape (N_rec,).

        Notes
        -----
        The spectral reflection coefficient accounts for sound
        propagation within the porous layer and is sampled along
        the modified DCIM sampling path.

        See Also
        --------
        sample_Vp_nlr_layer
            Sample the non-locally reacting reflection coefficient.
        predict_p
            Evaluate the sound pressure using the direct DCIM.
        """
        # Sample Vp
        Vp_sampled = self.sample_Vp_nlr_layer(k = k, k_p = k_p, 
                                  rho_p = rho_p, t_p = t_p)
        # Compute source amplitudes
        pres = self.predict_p(k, Vp_sampled)
        return pres

    def predict_uz_nlr_layer(self, k, k_p, rho_p, t_p):
        """
        Predict particle velocity above a non-locally reacting layer.

        Calculate the normalized vertical particle velocity at
        all receiver positions for a single frequency, considering
        an infinite material layer over a rigid backing.

        Parameters
        ----------
        k : float
            Acoustic wavenumber in air, in rad/m.
        k_p : complex
            Characteristic wavenumber of the material, in rad/m.
        rho_p : complex
            Effective characteristic density of the material,
            in kg/m^3.
        t_p : float
            Material layer thickness, in meters.

        Returns
        -------
        uz : numpy.ndarray, shape (N_rec,)
            Complex normalized vertical particle velocity at
            all receiver positions.

        See Also
        --------
        predict_p_nlr_layer
        predict_uz
        sample_Vp_nlr_layer
        """

        Vp_sampled = self.sample_Vp_nlr_layer(
            k=k, k_p=k_p, rho_p=rho_p, t_p=t_p)
        uz = self.predict_uz(k, Vp_sampled)
        return uz
    
    def predict_p_spk_nlr_layer(self):
        """
        Calculate the sound pressure spectra above a non-locally
        reacting porous layer over a rigid backing at all receivers.

        The pressure is evaluated at each frequency defined
        in the ``controls`` object, using the frequency-dependent
        acoustic properties of the porous medium.

        Notes
        -----
        The intrinsic wave number, dynamic density and layer
        thickness must have been previously defined in the
        ``material`` object through the attributes ``kp``,
        ``rhop`` and ``thickness``, respectively.

        The resulting complex pressure spectra are stored in
        the attribute ``pres_mtx``, with shape (N_rec, N_freq).

        See Also
        --------
        predict_p_nlr_layer
            Predict the sound pressure at a single frequency.
        predict_p_spk_lr
            Calculate the pressure spectra above a locally
            reacting surface.
        """
        # Initalize pressure matrix
        self.pres_mtx = np.zeros((self.receivers.coord.shape[0], 
                             len(self.controls.k0)), dtype = complex)
        # Initialize bar
        bar = tqdm(total=len(self.controls.k0),
                   desc='Calculating pressure spectra', ascii=False)
        
        # Freq loop
        for jk, k0 in enumerate(self.controls.k0):
            self.pres_mtx[:, jk] = self.predict_p_nlr_layer(k = k0, 
                                                            k_p = self.material.kp[jk],
                                                            rho_p = self.material.rhop[jk],
                                                            t_p = self.material.thickness)
            bar.update(1)
        bar.close()

    def predict_uz_spk_nlr_layer(self):
        """
        Predict particle velocity spectra above a non-locally reacting layer.

        Calculate the normalized vertical particle velocity at
        all receiver positions and frequencies, considering an
        infinite material layer over a rigid backing.

        The results are stored in the attribute ``uz_mtx``,
        with shape (N_rec, N_freq). Each row corresponds to a
        receiver and each column to a frequency.

        Notes
        -----
        The material's characteristic wavenumber, effective
        density and layer thickness must be defined before
        calling this method.

        See Also
        --------
        predict_uz_nlr_layer
        predict_p_spk_nlr_layer
        """

        self.uz_mtx = np.zeros((self.receivers.coord.shape[0],
            len(self.controls.k0)), dtype=complex)

        bar = tqdm(total=len(self.controls.k0),
                   desc='Calculating velocity spectra (NLR)', ascii=False)

        for jk, k0 in enumerate(self.controls.k0):
            self.uz_mtx[:, jk] = self.predict_uz_nlr_layer(
                k=k0, k_p=self.material.kp[jk],
                rho_p=self.material.rhop[jk], t_p=self.material.thickness)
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
    
    def _add_noise(self, snr=30, uncorr=False):
        """
        Add Gaussian noise to the simulated data (legacy method).

        Parameters
        ----------
        snr : float, default=30
            Target signal-to-noise ratio, in dB.
        uncorr : bool, default=False
            If True, noise variance is determined individually
            for each receiver and frequency. Otherwise, a common
            noise variance is used across receivers at each
            frequency.

        Notes
        -----
        The noisy pressure spectra overwrite ``pres_mtx``.

        This method is retained for legacy purposes.
        Use :meth:`add_noise` for new simulations.
        """
        signal = self.pres_mtx
        try:
            signal_u = self.uz_s[0]
        except:
            signal_u = np.zeros(1)
        if uncorr:
            signalPower_lin = (np.abs(signal)/np.sqrt(2))**2
            signalPower_dB = 10 * np.log10(signalPower_lin)
            noisePower_dB = signalPower_dB - snr
            noisePower_lin = 10 ** (noisePower_dB/10)
        else:
            # signalPower_lin = (np.abs(np.mean(signal, axis=0))/np.sqrt(2))**2
            signalPower_lin = ((np.mean(np.abs(signal), axis=0))/np.sqrt(2))**2
            signalPower_dB = 10 * np.log10(signalPower_lin)
            noisePower_dB = signalPower_dB - snr
            noisePower_lin = 10 ** (noisePower_dB/10)
            if signal_u.any() != 0:
                signalPower_lin_u = (np.abs(np.mean(signal_u, axis=0))/np.sqrt(2))**2
                signalPower_dB_u = 10 * np.log10(signalPower_lin_u)
                noisePower_dB_u = signalPower_dB_u - snr
                noisePower_lin_u = 10 ** (noisePower_dB_u/10)
        np.random.seed(0)
        noise = np.random.normal(0, np.sqrt(noisePower_lin), size = signal.shape) +\
                1j*np.random.normal(0, np.sqrt(noisePower_lin), size = signal.shape)
        # noise = 2*np.sqrt(noisePower_lin)*\
        #     (np.random.randn(signal.shape[0], signal.shape[1]) + 1j*np.random.randn(signal.shape[0], signal.shape[1]))
        self.pres_mtx = signal + noise
        if signal_u.any() != 0:
            # print('Adding noise to particle velocity')
            noise_u = np.random.normal(0, np.sqrt(noisePower_lin_u), size = signal_u.shape) +\
                1j*np.random.normal(0, np.sqrt(noisePower_lin_u), size = signal_u.shape)
            self.uz_s[0] = signal_u + noise_u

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
        """
        uz_dB = 20*np.log10(np.abs(self.uz_mtx))
        fig, ax = plot_spk_all_recs(self.controls.freq, uz_dB, 
                                    nrows=nrows, ncols=ncols, figsize = figsize, 
                                    xlims=xlims, ylims=ylims,
                                    ylabel=r"$|u_z|$ [dB]", label_prefix='R.',
                                    legend=True)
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
        
    
        
        
        

