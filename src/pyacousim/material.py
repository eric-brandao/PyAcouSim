"""
Equivalent fluid models and acoustic response of porous materials.

This module provides analytical models for the acoustic properties
of porous materials and the plane wave response of porous layers
under different backing conditions.
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
from pyacoucore import ControlsAir, utils
from pyacoucore.plotting import give_me_an_ax, plot_spk_re_imag, plot_absorption_theta

class PorousAbsorber():
    r"""
    Equivalent fluid modelling of porous sound-absorbing materials.

    This class provides analytical models for the frequency-dependent
    acoustic properties of porous materials under the equivalent
    fluid assumption, considering a motionless solid frame.

    The available material models include Delany and Bazley, Miki,
    and Johnson-Champoux-Allard (JCA).

    The equivalent fluid properties can be used to calculate the
    acoustic response of porous layers under plane wave incidence
    for different material configurations, including rigidly backed
    layers and layers backed by an air gap over a rigid surface.

    The class also provides methods for visualizing the equivalent
    fluid properties, surface impedance, reflection coefficient and
    sound absorption coefficient.

    Parameters
    ----------
    controls_air : ControlsAir
        Instance of the ControlsAir class from PyAcouCore,
        containing the acoustic properties of air and the
        frequency discretization.

    Attributes
    ----------
    controls : ControlsAir
        Reference to the supplied air properties and frequency
        discretization object.
    Z0 : float
        Characteristic impedance of air, in Pa s/m.
    model : str
        Name of the selected equivalent fluid model.
    resistivity : float
        Static airflow resistivity of the porous material,
        in Ns/m^4.
    porosity : float
        Open porosity of the material (dimensionless).
        Available for the JCA model.
    tortuosity : float
        High-frequency tortuosity (dimensionless).
        Available for the JCA model.
    lam : float
        Viscous characteristic length, in m.
        Available for the JCA model.
    lam_l : float
        Thermal characteristic length, in m.
        Available for the JCA model.
    Zp : numpy.ndarray
        Complex characteristic impedance of the porous material,
        in Pa s/m, with shape (Nf,).
    kp : numpy.ndarray
        Complex wave number of the porous material,
        in rad/m, with shape (Nf,).
    cp : numpy.ndarray
        Complex effective sound speed of the porous material,
        in m/s, with shape (Nf,).
    rhop : numpy.ndarray
        Complex effective density of the porous material,
        in kg/m^3, with shape (Nf,).
    bulkp : numpy.ndarray
        Complex effective bulk modulus of the porous material,
        in Pa, with shape (Nf,).
    theta : array_like
        Angles of incidence measured from the surface normal,
        in rad, with shape (Ntheta,).
    material_scene : str
        Description of the selected material configuration.
    Zs : numpy.ndarray
        Complex surface impedance, in Pa s/m,
        with shape (Ntheta, Nf).
    Vp : numpy.ndarray
        Complex pressure reflection coefficient (dimensionless),
        with shape (Ntheta, Nf).
    alpha : numpy.ndarray
        Sound absorption coefficient (dimensionless),
        with shape (Ntheta, Nf).

    Notes
    -----
    Nf denotes the number of frequency points and Ntheta denotes
    the number of angles of incidence.

    The modelling procedure consists of two stages. First, an
    equivalent fluid model is selected to calculate the intrinsic
    acoustic properties of the porous material. Second, a material
    configuration is defined to calculate its acoustic response
    under plane wave incidence.

    The equivalent fluid properties are related through

    .. math::

        c_{\mathrm{p}} = \frac{\omega}{k_{\mathrm{p}}},

    .. math::

        \rho_{\mathrm{p}} = \frac{Z_{\mathrm{p}}}{c_{\mathrm{p}}},

    and

    .. math::

        K_{\mathrm{p}} = \frac{Z_{\mathrm{p}}^2}{\rho_{\mathrm{p}}},

    where :math:`\omega` is the angular frequency.

    The material configurations account for the angle-dependent
    propagation within the porous layer, corresponding to an
    extended-reaction description of the material.

    Only the controls and Z0 attributes are initialized upon
    instantiation. The remaining attributes are created when
    the corresponding material model or configuration method
    is called.

    The calculation methods update the instance attributes
    in place.

    Examples
    --------
    Create a porous material using the Miki equivalent fluid
    model:

    >>> from pyacoucore import ControlsAir
    >>> from pyacousim import PorousAbsorber
    >>> import numpy as np
    >>> controls = ControlsAir(freq_init=100, freq_end=5000,
    ...                        freq_step=10)
    >>> material = PorousAbsorber(controls)
    >>> material.miki(resistivity=10000)

    Calculate the acoustic response of a 50 mm thick porous
    layer over a rigid backing for three angles of incidence:

    >>> theta = np.deg2rad([0, 45, 75])
    >>> material.layer_over_rigid(thickness=0.05, theta=theta)

    Visualize the equivalent fluid properties:

    >>> material.plot_Zp()
    >>> material.plot_kp()

    Visualize the angle-dependent acoustic response:

    >>> material.plot_zs()
    >>> material.plot_absorption()
    >>> ax = material.plot_absorption_theta(freq2plot=1000)

    See Also
    --------
    pyacoucore.ControlsAir
    """

    def __init__(self, controls_air):
        """Initialize the porous absorber model."""

        self.controls = controls_air
        self.Z0 = self.controls.rho0 * self.controls.c0

    def delany_bazley(self, resistivity = 10000.0):
        r"""
        Calculate the equivalent fluid properties using the Delany
        and Bazley model [Delany1970]_.

        This empirical model describes the frequency-dependent acoustic
        properties of fibrous porous materials using the static airflow
        resistivity as the only material input parameter.

        Parameters
        ----------
        resistivity : float, optional
            Static airflow resistivity of the porous material,
            in Ns/m^4. Default is 10000.0.

        Returns
        -------
        None
            Updates the instance attributes model, resistivity, Zp,
            kp, cp, rhop and bulkp in place.

        Notes
        -----
        The normalized characteristic impedance and wave number
        are calculated as

        .. math::

            \frac{Z_{\mathrm{p}}}{Z_0}
            = 1 + 9.08 X^{-0.75}
            - \mathrm{j}\,11.9 X^{-0.73},

        .. math::

            \frac{k_{\mathrm{p}}}{k_0}
            = 1 + 10.8 X^{-0.70}
            - \mathrm{j}\,10.3 X^{-0.59},

        where

        .. math::

            X = \frac{1000 f}{\sigma},

        with :math:`f` being the frequency in Hz and :math:`\sigma`
        the static airflow resistivity in Ns/m^4.

        The complex effective sound speed, density and bulk modulus
        are subsequently derived from the characteristic impedance
        and wave number.

        All calculated equivalent fluid properties are stored as
        complex arrays of shape (Nf,), where Nf is the number of
        frequency points defined in the controls object.

        The model is empirical and its accuracy depends on the
        material characteristics and frequency range. Positive
        frequencies and positive airflow resistivity are required.

        References
        ----------
        .. [Delany1970] M. E. Delany and E. N. Bazley, "Acoustical properties
            of fibrous absorbent materials," Applied Acoustics,
            vol. 3, no. 2, pp. 105-116, 1970.

        Examples
        --------
        >>> from pyacoucore import ControlsAir
        >>> from pyacousim import PorousAbsorber
        >>> controls = ControlsAir()
        >>> material = PorousAbsorber(controls)
        >>> material.delany_bazley(resistivity=15000.0)
        >>> material.plot_Zp()
        >>> material.plot_kp()

        See Also
        --------
        miki : Miki empirical equivalent fluid model.
        jca : Johnson-Champoux-Allard equivalent fluid model.
        """

        self.model = 'Delany and Bazley'
        self.resistivity = resistivity
        X = 1000.0 * self.controls.freq / self.resistivity
        k0 = self.controls.w / self.controls.c0
        self.Zp = self.Z0 * (1 + 9.08 * X ** (-0.75) -\
                             1j * (11.9 * X ** (-0.73)))
        self.kp = -1j * k0 * (10.3 * X ** (-0.59) +\
                              1j * (1 + 10.8 * X ** (-0.7)))
        self.cp = self.controls.w / self.kp
        self.rhop = self.Zp/self.cp
        self.bulkp = self.Zp**2 / self.rhop

    def miki(self, resistivity=10000.0):
        r"""
        Calculate the equivalent fluid properties using the Miki model [Miki1990]_.

        The Miki model is a modification of the empirical Delany and
        Bazley model, introduced to improve the physical consistency
        of the predicted acoustic properties of porous materials.

        The static airflow resistivity is the only material input
        parameter.

        Parameters
        ----------
        resistivity : float, optional
            Static airflow resistivity of the porous material,
            in Ns/m^4. Default is 10000.0.

        Returns
        -------
        None
            Updates the instance attributes model, resistivity, Zp,
            kp, cp, rhop and bulkp in place.

        Notes
        -----
        The normalized characteristic impedance and wave number
        are calculated as

        .. math::

            \frac{Z_{\mathrm{p}}}{Z_0}
            = 1 + 0.070 X^{-0.632}
            - \mathrm{j}\,0.107 X^{-0.632},

        .. math::

            \frac{k_{\mathrm{p}}}{k_0}
            = 1 + 0.109 X^{-0.618}
            - \mathrm{j}\,0.160 X^{-0.618},

        where

        .. math::

            X = \frac{f}{\sigma},

        with :math:`f` being the frequency in Hz and :math:`\sigma`
        the static airflow resistivity in Ns/m^4.

        The complex effective sound speed, density and bulk modulus
        are subsequently derived from the characteristic impedance
        and wave number.

        All calculated equivalent fluid properties are stored as
        complex arrays of shape (Nf,), where Nf is the number of
        frequency points defined in the controls object.

        The model is empirical and its accuracy depends on the
        material characteristics and frequency range. Positive
        frequencies and positive airflow resistivity are required.

        References
        ----------
        .. [Miki1990] Y. Miki, "Acoustical properties of porous materials
            - Modifications of Delany-Bazley models,"
            Journal of the Acoustical Society of Japan (E),
            vol. 11, no. 1, pp. 19-24, 1990.

        Examples
        --------
        >>> from pyacoucore import ControlsAir
        >>> from pyacousim import PorousAbsorber
        >>> controls = ControlsAir()
        >>> material = PorousAbsorber(controls)
        >>> material.miki(resistivity=15000.0)
        >>> material.plot_Zp()
        >>> material.plot_kp()

        See Also
        --------
        delany_bazley : Delany and Bazley empirical equivalent fluid model.
        jca : Johnson-Champoux-Allard equivalent fluid model.
        """
        self.model = 'Miki'
        self.resistivity = resistivity
        X = self.controls.freq / self.resistivity
        k0 = self.controls.w / self.controls.c0
        self.Zp = self.Z0 * (1 + 0.070 * X ** (-0.632) -\
                             1j * (0.107 * X ** (-0.632)))
        self.kp = -1j * k0 * (0.160 * X ** (-0.618) +\
                              1j * (1 + 0.109 * X ** (-0.618)))
        self.cp = self.controls.w / self.kp
        self.rhop = self.Zp/self.cp
        self.bulkp = self.Zp**2 / self.rhop

    def jca(self, resistivity=10000.0, porosity=0.99,
        tortuosity=1.00, lam=300e-6, lam_l=600e-6):
        r"""
        Calculate the equivalent fluid properties using the
        Johnson-Champoux-Allard (JCA) model [Johnson1987]_, [Champoux1991]_.

        The JCA model describes the frequency-dependent acoustic
        properties of porous materials with a motionless solid frame,
        accounting for viscous and thermal dissipation mechanisms
        within the pore structure.

        The model is based on five macroscopic material parameters:
        static airflow resistivity, open porosity, high-frequency
        tortuosity, viscous characteristic length and thermal
        characteristic length.

        Parameters
        ----------
        resistivity : float, optional
            Static airflow resistivity of the porous material,
            in Ns/m^4. Default is 10000.0.
        porosity : float, optional
            Open porosity of the material, defined as the ratio
            of interconnected pore volume to total material volume
            (dimensionless). Default is 0.99.
        tortuosity : float, optional
            High-frequency tortuosity of the pore structure
            (dimensionless). Default is 1.0.
        lam : float, optional
            Viscous characteristic length, in m, associated with
            viscous interactions between the fluid and the pore walls.
            Default is 300e-6.
        lam_l : float, optional
            Thermal characteristic length, in m, associated with
            thermal exchanges between the fluid and the pore walls.
            Default is 600e-6.

        Returns
        -------
        None
            Updates the instance attributes model, resistivity,
            porosity, tortuosity, lam, lam_l, Zp, kp, cp, rhop
            and bulkp in place.

        Warns
        -----
        UserWarning
            If the thermal characteristic length is smaller than
            or equal to the viscous characteristic length. In this
            case, the thermal characteristic length is replaced
            by twice the viscous characteristic length.

        Notes
        -----
        The dynamic viscous and thermal effects are described by
        frequency-dependent complex functions.

        The static viscous permeability is calculated as

        .. math::

            q_0 = \frac{\eta}{\sigma},

        where :math:`\eta` is the dynamic viscosity of air and
        :math:`\sigma` is the static airflow resistivity.

        The thermal permeability parameter used in the present
        formulation is calculated as

        .. math::

            q'_0 = \frac{\phi \Lambda'^2}{8},

        where :math:`\phi` is the open porosity and
        :math:`\Lambda'` is the thermal characteristic length.

        The viscous correction function is given by

        .. math::

            G_{\mathrm{v}}(\omega) =
            \sqrt{
                1 +
                \left(
                    \frac{2\alpha_\infty q_0}
                        {\phi\Lambda}
                \right)^2
                \frac{\mathrm{j}\omega}{\nu}
            },

        where :math:`\alpha_\infty` is the high-frequency tortuosity,
        :math:`\Lambda` is the viscous characteristic length and
        :math:`\nu = \eta/\rho_0` is the kinematic viscosity of air.

        The thermal correction function is given by

        .. math::

            G_{\mathrm{t}}(\omega) =
            \sqrt{
                1 +
                \left(\frac{\Lambda'}{4}\right)^2
                \frac{\mathrm{j}\omega}{\nu'}
            },

        where :math:`\nu' = \nu/\mathrm{Pr}` and
        :math:`\mathrm{Pr}` is the Prandtl number.

        The complex dynamic density is calculated as

        .. math::

            \rho_{\mathrm{p}}(\omega) =
            \rho_0
            \left[
                \alpha_\infty +
                \frac{\nu\phi}
                    {\mathrm{j}\omega q_0}
                G_{\mathrm{v}}(\omega)
            \right].

        The complex dynamic bulk modulus is calculated as

        .. math::

            K_{\mathrm{p}}(\omega) =
            \frac{\gamma P_0}{
                \gamma -
                \dfrac{\gamma-1}{
                    1 +
                    \dfrac{\nu'\phi}
                        {\mathrm{j}\omega q'_0}
                    G_{\mathrm{t}}(\omega)
                }
            },

        where :math:`\gamma` is the ratio of specific heats and
        :math:`P_0` is the static atmospheric pressure.

        The characteristic impedance and wave number are
        subsequently calculated as

        .. math::

            Z_{\mathrm{p}} =
            \sqrt{\rho_{\mathrm{p}}K_{\mathrm{p}}},

        .. math::

            k_{\mathrm{p}} =
            \omega\sqrt{
                \frac{\rho_{\mathrm{p}}}{K_{\mathrm{p}}}
            }.

        The complex effective sound speed, density and bulk modulus
        are stored together with the characteristic impedance and
        wave number as arrays of shape (Nf,), where Nf is the number
        of frequency points defined in the controls object.

        The present implementation uses fixed values for the
        dynamic viscosity of air (1.84e-5 Pa s), Prandtl number
        (0.77), ratio of specific heats (1.4) and atmospheric
        pressure (101320 Pa). The air density is obtained from
        the supplied controls object.

        Physically meaningful material parameters satisfy

        .. math::

            \sigma > 0, \qquad
            0 < \phi \leq 1, \qquad
            \alpha_\infty \geq 1, \qquad
            0 < \Lambda < \Lambda'.

        Positive frequencies are required. These input conditions
        are not explicitly validated by the current implementation.

        References
        ----------
        .. [Johnson1987] D. L. Johnson, J. Koplik and R. Dashen,
            "Theory of dynamic permeability and tortuosity in
            fluid-saturated porous media," Journal of Fluid Mechanics,
            vol. 176, pp. 379-402, 1987.

        .. [Champoux1991] Y. Champoux and J.-F. Allard,
            "Dynamic tortuosity and bulk modulus in air-saturated
            porous media," Journal of Applied Physics,
            vol. 70, no. 4, pp. 1975-1979, 1991.

        Examples
        --------
        >>> from pyacoucore import ControlsAir
        >>> from pyacousim import PorousAbsorber
        >>> controls = ControlsAir()
        >>> material = PorousAbsorber(controls)
        >>> material.jca(resistivity=15000.0,
        ...              porosity=0.98,
        ...              tortuosity=1.05,
        ...              lam=100e-6,
        ...              lam_l=200e-6)
        >>> material.plot_Zp()
        >>> material.plot_kp()
        >>> material.plot_rhop()
        >>> material.plot_bulkp()

        See Also
        --------
        delany_bazley : Delany and Bazley empirical equivalent fluid model.
        miki : Miki empirical equivalent fluid model.
        """
        self.model = 'JCA'
        self.resistivity = resistivity
        self.porosity = porosity
        self.tortuosity = tortuosity
        self.lam = lam
        # maybe improve conditioning here
        if lam_l > self.lam:
            self.lam_l = lam_l
        else:
            # Raise an warning or error here
            self.lam_l = 2.0 * self.lam
            warnings.warn('You provided a thermal characteristic lengh smaller than the viscous characteristic lengh.'+\
            'I took the liberty to fix it for you with the double value.')
        # Hyper parameters
        eta = 1.84e-5
        b2 = 0.77
        gamma = 1.4
        p0 = 101320
        v = eta / self.controls.rho0
        v_l = v / b2
        # Calculations     
        q0 = eta / self.resistivity
        q0_l = self.porosity * (self.lam_l ** 2) / 8.0
        gw = (1 + ((2 * self.tortuosity * q0 / (self.porosity * self.lam)) ** 2) * (1j * self.controls.w / v)) ** 0.5
        gw_l = (1 + ((self.lam_l / 4) ** 2) * (1j * self.controls.w / v_l)) ** 0.5
        self.rhop = self.controls.rho0 * (self.tortuosity + ((v * self.porosity) / (1j * self.controls.w * q0)) * gw)
        kappa_p = gamma * p0 / (gamma - ((gamma - 1.0) / (1 + ((v_l * self.porosity) / (1j * self.controls.w * q0_l)) * gw_l)))
        self.Zp = (self.rhop * kappa_p) ** 0.5
        self.kp = self.controls.w * ((self.rhop / kappa_p) ** 0.5)
        self.cp = self.controls.w / self.kp
        self.rhop = self.Zp/self.cp
        self.bulkp = self.Zp**2 / self.rhop

    def layer_over_rigid(self, thickness=25.0/1000, theta=0.0):
        r"""
        Calculate the acoustic response of a porous layer over
        a rigid backing.

        The surface impedance, pressure reflection coefficient and
        sound absorption coefficient are calculated as functions of
        frequency and angle of incidence, considering plane wave
        incidence on a laterally infinite porous layer.

        Parameters
        ----------
        thickness : float, optional
            Thickness of the porous layer, in m.
            Default is 0.025 (25 mm).
        theta : float or array_like, optional
            Angles of incidence measured from the surface normal,
            in rad. Default is 0.0 (normal incidence).

        Returns
        -------
        None
            Updates the instance attributes thickness, theta,
            material_scene, Zs, Vp and alpha in place.

        Notes
        -----
        An equivalent fluid model must be selected before calling
        this method, in order to calculate the characteristic
        impedance and wave number of the porous material.

        The complex refraction index is defined as

        .. math::

            n = \frac{k_{\mathrm{p}}}{k_0},

        where :math:`k_{\mathrm{p}}` and :math:`k_0` are the wave
        numbers in the porous material and in air, respectively.

        According to Snell's law, the complex angle of refraction
        within the porous material is given by

        .. math::

            \theta_{\mathrm{t}} =
            \arcsin\left(\frac{\sin\theta}{n}\right).

        The normal component of the wave number within the porous
        material is calculated as

        .. math::

            k_{z,\mathrm{p}} =
            k_{\mathrm{p}}\cos\theta_{\mathrm{t}}.

        Considering a rigid backing, the surface impedance of the
        porous layer is given by

        .. math::

            Z_{\mathrm{s}}(\omega,\theta) =
            -\mathrm{j}Z_{\mathrm{p}}
            \frac{k_{\mathrm{p}}}{k_{z,\mathrm{p}}}
            \cot(k_{z,\mathrm{p}}d),

        where :math:`d` is the thickness of the porous layer and
        :math:`Z_{\mathrm{p}}` is its characteristic impedance.

        The pressure reflection coefficient is calculated as

        .. math::

            V_{\mathrm{p}}(\omega,\theta) =
            \frac{
                Z_{\mathrm{s}}(\omega,\theta)\cos\theta - Z_0
            }{
                Z_{\mathrm{s}}(\omega,\theta)\cos\theta + Z_0
            },

        where :math:`Z_0` is the characteristic impedance of air.

        Since the rigid backing prevents sound transmission,
        the sound absorption coefficient is given by

        .. math::

            \alpha(\omega,\theta) =
            1 - |V_{\mathrm{p}}(\omega,\theta)|^2.

        The dependence of the surface impedance on the angle of
        incidence accounts for the extended-reaction behaviour
        of the porous layer.

        The calculated surface impedance, reflection coefficient
        and absorption coefficient are stored in arrays of shape
        (Ntheta, Nf), where Ntheta is the number of angles of
        incidence and Nf is the number of frequency points.

        The layer thickness and frequencies must be positive.
        Angles of incidence should range from normal incidence
        to angles below grazing incidence.

        Examples
        --------
        >>> import numpy as np
        >>> from pyacoucore import ControlsAir
        >>> from pyacousim import PorousAbsorber
        >>> controls = ControlsAir()
        >>> material = PorousAbsorber(controls)
        >>> material.miki(resistivity=10000.0)
        >>> material.layer_over_rigid(
        ...     thickness=0.05,
        ...     theta=np.deg2rad([0, 45, 75]))
        >>> material.plot_zs()
        >>> material.plot_absorption()

        See Also
        --------
        layer_over_airgap : Porous layer backed by an air gap.
        """
        self.thickness = thickness
        self.theta = np.atleast_1d(np.asarray(theta, dtype=float))
        self.material_scene = r"Layer of thickness {:.4f} [m] over rigid backing".format(self.thickness)
        # Refraction index
        n_index = self.kp / self.controls.k0
        # initialize
        self.Zs = np.zeros((len(self.theta), len(self.controls.freq)), dtype = complex)
        self.Vp = np.zeros((len(self.theta), len(self.controls.freq)), dtype = complex)
        self.alpha = np.zeros((len(self.theta), len(self.controls.freq)))
        # Loop over angles of incidence
        for jt, the in enumerate(self.theta):
            theta_t = np.arcsin(np.sin(the)/n_index) # refraction angle
            kzp = self.kp * np.cos(theta_t)
            self.Zs[jt,:] = -1j * self.Zp * (np.divide(self.kp, kzp)) *\
                (1 / np.tan(kzp * self.thickness))
            self.Vp[jt,:] = (self.Zs[jt,:] * np.cos(the) - self.Z0) /\
                (self.Zs[jt,:] * np.cos(the) + self.Z0)
            self.alpha[jt,:] = 1 - (np.abs(self.Vp[jt,:])) ** 2.0
        #return self.Zs, self.Vp, self.alpha
    
    def layer_over_airgap(self, thick_sample=25.0/1000,
                      thick_gap=10.0/1000, theta=0.0):
        r"""
        Calculate the acoustic response of a porous layer backed
        by an air gap over a rigid surface.

        The surface impedance, pressure reflection coefficient and
        sound absorption coefficient are calculated as functions of
        frequency and angle of incidence, considering plane wave
        incidence on a laterally infinite porous layer separated
        from a rigid backing by an air gap.

        Parameters
        ----------
        thick_sample : float, optional
            Thickness of the porous layer, in m.
            Default is 0.025 (25 mm).
        thick_gap : float, optional
            Thickness of the air gap between the porous layer
            and the rigid backing, in m.
            Default is 0.01 (10 mm).
        theta : float or array_like, optional
            Angles of incidence measured from the surface normal,
            in rad. Default is 0.0 (normal incidence).

        Returns
        -------
        None
            Updates the instance attributes thick_sample, thick_gap,
            theta, material_scene, Zs, Vp and alpha in place.

        Notes
        -----
        An equivalent fluid model must be selected before calling
        this method, in order to calculate the characteristic
        impedance and wave number of the porous material.

        The acoustic response is calculated recursively, starting
        with the surface impedance at the interface between the
        porous layer and the air gap.

        The refraction indices at the air-porous and porous-air
        interfaces are defined, respectively, as

        .. math::

            n_1 = \frac{k_{\mathrm{p}}}{k_0},
            \qquad
            n_2 = \frac{k_0}{k_{\mathrm{p}}}.

        According to Snell's law, the refraction angles within
        the porous layer and the air gap are calculated as

        .. math::

            \theta_{\mathrm{t},1} =
            \arcsin\left(\frac{\sin\theta}{n_1}\right),

        .. math::

            \theta_{\mathrm{t},2} =
            \arcsin\left(
                \frac{\sin\theta_{\mathrm{t},1}}{n_2}
            \right).

        The normal component of the wave number within the
        air gap is given by

        .. math::

            k_{z,2} = k_0\cos\theta_{\mathrm{t},2}.

        The surface impedance at the top of the rigidly backed
        air gap is calculated as

        .. math::

            Z_{\mathrm{s},2} =
            -\mathrm{j}Z_0
            \frac{k_0}{k_{z,2}}
            \cot(k_{z,2}d_{\mathrm{a}}),

        where :math:`d_{\mathrm{a}}` is the thickness of the
        air gap.

        The normal component of the wave number and the
        characteristic impedance associated with normal particle
        velocity within the porous layer are defined as

        .. math::

            k_{z,\mathrm{p}} =
            k_{\mathrm{p}}\cos\theta_{\mathrm{t},1},

        .. math::

            Z_{\mathrm{p},n} =
            \frac{Z_{\mathrm{p}}}{\cos\theta_{\mathrm{t},1}}.

        The surface impedance at the exposed surface of the
        porous layer is then given by

        .. math::

            Z_{\mathrm{s}} =
            Z_{\mathrm{p},n}
            \frac{
                Z_{\mathrm{s},2}
                - \mathrm{j}Z_{\mathrm{p},n}
                \cot(k_{z,\mathrm{p}}d_{\mathrm{p}})
            }{
                Z_{\mathrm{p},n}
                - \mathrm{j}Z_{\mathrm{s},2}
                \cot(k_{z,\mathrm{p}}d_{\mathrm{p}})
            },

        where :math:`d_{\mathrm{p}}` is the thickness of the
        porous layer.

        Equivalently, the impedance transformation can be
        expressed as

        .. math::

            Z_{\mathrm{s}} =
            Z_{\mathrm{p},n}
            \frac{
                Z_{\mathrm{p},n}
                - \mathrm{j}Z_{\mathrm{s},2}
                \cot(k_{z,\mathrm{p}}d_{\mathrm{p}})
            }{
                Z_{\mathrm{s},2}
                - \mathrm{j}Z_{\mathrm{p},n}
                \cot(k_{z,\mathrm{p}}d_{\mathrm{p}})
            }.

        The pressure reflection coefficient is calculated as

        .. math::

            V_{\mathrm{p}}(\omega,\theta) =
            \frac{
                Z_{\mathrm{s}}(\omega,\theta)\cos\theta - Z_0
            }{
                Z_{\mathrm{s}}(\omega,\theta)\cos\theta + Z_0
            }.

        Since the rigid backing prevents sound transmission,
        the sound absorption coefficient is given by

        .. math::

            \alpha(\omega,\theta) =
            1 - |V_{\mathrm{p}}(\omega,\theta)|^2.

        The propagation within the air gap is considered lossless.
        Viscous and thermal dissipation within the porous layer
        are accounted for by the selected equivalent fluid model.

        The calculated surface impedance, reflection coefficient
        and absorption coefficient are stored in arrays of shape
        (Ntheta, Nf), where Ntheta is the number of angles of
        incidence and Nf is the number of frequency points.

        Both layer thicknesses and frequencies must be positive.
        Angles of incidence should range from normal incidence
        to angles below grazing incidence.

        Examples
        --------
        >>> import numpy as np
        >>> from pyacoucore import ControlsAir
        >>> from pyacousim import PorousAbsorber
        >>> controls = ControlsAir()
        >>> material = PorousAbsorber(controls)
        >>> material.miki(resistivity=10000.0)
        >>> material.layer_over_airgap(
        ...     thick_sample=0.05,
        ...     thick_gap=0.10,
        ...     theta=np.deg2rad([0, 45, 75]))
        >>> material.plot_zs()
        >>> material.plot_absorption()

        See Also
        --------
        layer_over_rigid : Porous layer directly over a rigid backing.
        """
        self.thick_sample = thick_sample
        self.thick_gap = thick_gap
        self.theta = np.atleast_1d(np.asarray(theta, dtype=float))
        self.material_scene = r"Layer ({:.4f} [m]) over an air gap ({:.4f} [m]) and rigid backing".format(self.thick_sample, self.thick_gap)
        # Refraction indices
        n_1 = self.kp/self.controls.k0
        n_2 = self.controls.k0/self.kp
        # initialize
        self.Zs = np.zeros((len(self.theta), len(self.controls.freq)), dtype = complex)
        self.Vp = np.zeros((len(self.theta), len(self.controls.freq)), dtype = complex)
        self.alpha = np.zeros((len(self.theta), len(self.controls.freq)))
        # Loop over angles of incidence
        for jt, the in enumerate(self.theta):
            theta_t1 = np.arcsin(np.sin(the)/n_1)
            theta_t2 = np.arcsin(np.sin(theta_t1)/n_2)
            # surface impedance at the top of air gap
            kz2 = self.controls.k0 * np.cos(theta_t2)
            Zs2 = -1j * self.Z0 * (np.divide(self.controls.k0, kz2)) * (1 / np.tan(kz2 * self.thick_gap))
            # surface impedance at the top of porous layer
            self.Zs[jt,:] = np.divide((-1j*Zs2*self.Zp*np.cos(theta_t1)*\
                (1/np.tan(self.kp*np.cos(theta_t1)*self.thick_sample)) + (self.Zp)**2),
                (Zs2*((np.cos(theta_t1))**2) - 1j*self.Zp*np.cos(theta_t1)*\
                (1/np.tan(self.kp*np.cos(theta_t1)*self.thick_sample))))
            self.Vp[jt,:] = (self.Zs[jt,:] * np.cos(the) - self.Z0) /\
                            (self.Zs[jt,:] * np.cos(the) + self.Z0)
            self.alpha[jt,:] = 1 - (np.abs(self.Vp[jt,:])) ** 2.0

    def plot_Zp(self, normalize = True):
        r"""
        Plot the real and imaginary parts of the characteristic
        impedance of the porous material as functions of frequency.

        Parameters
        ----------
        normalize : bool, optional
            If True, normalize the characteristic impedance by
            the characteristic impedance of air, :math:`Z_0`.
            Default is True.
        """
        if normalize:
            Zp = self.Zp/self.Z0
            ylabels = [r"$\mathcal{R}e\left\{Z_{\text{p}}/Z_0\right\}$ [-]",
                       r"$\mathcal{I}m\left\{Z_{\text{p}}/Z_0\right\}$ [-]"]
        else:
            Zp = self.Zp
            ylabels = [r"$\mathcal{R}e\left\{Z_{\text{p}}\right\}$ [Pa s/m$]",
                       r"$\mathcal{I}m\left\{Z_{\text{p}}\right\}$ [Pa s/m$]"]
        self.plot_re_im(Zp, ylabels)

    def plot_kp(self, normalize = True):
        r"""
        Plot the real and imaginary parts of the complex wave
        number of the porous material as functions of frequency.

        Parameters
        ----------
        normalize : bool, optional
            If True, normalize the wave number by the wave
            number in air, :math:`k_0`. Default is True.
        """
        if normalize:
            kp = self.kp/self.controls.k0
            ylabels = [r"$\mathcal{R}e\left\{k_{\text{p}}/k_0\right\}$ [-]",
                        r"$\mathcal{I}m\left\{k_{\text{p}}/k_0\right\}$ [-]"]
        else:
            kp = self.kp
            ylabels = [r"$\mathcal{R}e\left\{k_{\text{p}}\right\}$ [rad/m]",
                        r"$\mathcal{I}m\left\{k_{\text{p}}\right\}$ [rad/m]"]
        self.plot_re_im(kp, ylabels)

    def plot_rhop(self, normalize = True):
        r"""
        Plot the real and imaginary parts of the effective
        density of the porous material as functions of frequency.

        Parameters
        ----------
        normalize : bool, optional
            If True, normalize the effective density by the
            density of air, :math:`\rho_0`. Default is True.
        """
        if normalize:
            rhop = self.rhop/self.controls.rho0
            ylabels = [r"$\mathcal{R}e\left\{\rho_{\text{p}}/\rho_0\right\}$ [-]",
                        r"$\mathcal{I}m\left\{\rho_{\text{p}}/\rho_0\right\}$ [-]"]
        else:
            rhop = self.rhop
            ylabels = [r"$\mathcal{R}e\left\{\rho_{\text{p}}\right\}$ [kg/m$^3$]",
                        r"$\mathcal{I}m\left\{\rho_{\text{p}}\right\}$ [kg/m$^3$]"]
        self.plot_re_im(rhop, ylabels)

    def plot_cp(self, normalize = True):
        r"""
        Plot the real and imaginary parts of the effective sound
        speed in the porous material as functions of frequency.

        Parameters
        ----------
        normalize : bool, optional
            If True, normalize the effective sound speed by the
            sound speed in air, :math:`c_0`. Default is True.
        """
        if normalize:
            cp = self.cp/self.controls.c0
            ylabels = [r"$\mathcal{R}e\left\{c_{\text{p}}/c_0\right\}$ [-]",
                        r"$\mathcal{I}m\left\{c_{\text{p}}/c_0\right\}$ [-]"]
        else:
            cp = self.cp
            ylabels = [r"$\mathcal{R}e\left\{c_{\text{p}}\right\}$ [m/s]",
                        r"$\mathcal{I}m\left\{c_{\text{p}}\right\}$ [m/s]"]
        self.plot_re_im(cp, ylabels)

    def plot_bulkp(self):
        """
        Plot the real and imaginary parts of the effective bulk
        modulus of the porous material as functions of frequency.

        The bulk modulus is expressed in Pa.
        """
        ylabels = [r"$\mathcal{R}e\left\{\kappa_{\text{p}}\right\}$ [Pa]",
                    r"$\mathcal{I}m\left\{\kappa_{\text{p}}\right\}$ [Pa]"]
        self.plot_re_im(self.bulkp, ylabels)

    def plot_re_im(self, spk, ylabels):
        """
        Plot the real and imaginary parts of a complex spectrum
        in two separate subplots.

        Parameters
        ----------
        spk : array_like
            Complex spectrum with shape (Nf,), where Nf is the
            number of frequency points.
        ylabels : list of str
            Vertical axis labels for the real and imaginary
            parts, respectively.
        """
        ax = plot_spk_re_imag(self.controls.freq, spk, ax = None,
                                xlims = (self.controls.freq[0], self.controls.freq[-1]), ylims = None,
                                color = 'k', linewidth = 1.5, linestyle = '-',
                                alpha = 1.0, label = None, figsize = (6,4))
        ax[0,0].set_ylabel(ylabels[0])
        ax[1,0].set_ylabel(ylabels[1])
        plt.tight_layout()

    def plot_zs(self, normalize = True):
        r"""
        Plot the real and imaginary parts of the surface impedance
        as functions of frequency for each angle of incidence.

        Parameters
        ----------
        normalize : bool, optional
            If True, normalize the surface impedance by the
            characteristic impedance of air, :math:`Z_0`.
            Default is True.
        """
        if normalize:
            Zs = self.Zs/self.Z0
            ylabels = [r"$\mathcal{R}e\left\{Z_{\text{s}}/Z_0\right\}$ [-]",
                        r"$\mathcal{I}m\left\{Z_{\text{s}}/Z_0\right\}$ [-]"]
        else:
            Zs = self.Zs
            ylabels = [r"$\mathcal{R}e\left\{Z_{\text{s}}\right\}$ [Pa s/m$]",
                        r"$\mathcal{I}m\left\{Z_{\text{s}}\right\}$ [Pa s/m$]"]
        _, ax = give_me_an_ax(figshape = (2, 1), figsize = (6,4))
        for j in range(len(self.theta)):
            ax[0,0].semilogx(self.controls.freq, np.real(Zs[j,:]), 
                             label = r"$\theta = {:.1f}$ [$^\circ$]".format(np.rad2deg(self.theta[j])))
            ax[1,0].semilogx(self.controls.freq, np.imag(Zs[j,:]))
            ax[0,0].legend()
        xticks = [16, 31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
        xlabels = [str(num) for num in xticks]
        for j in range(2):
            ax[j,0].grid(linestyle = '--')
            ax[j,0].set_ylabel(ylabels[j])
            ax[j,0].set_xlabel("Frequency [Hz]")
            ax[j,0].set_xticks(xticks, xlabels)
            ax[j,0].minorticks_off()
            ax[j,0].set_xlim((self.controls.freq[0], self.controls.freq[-1]))

    def plot_vp(self,):
        """
        Plot the real and imaginary parts of the pressure reflection
        coefficient as functions of frequency for each angle of
        incidence.
        """
        ylabels = [r"$\mathcal{R}e\left\{V_{\text{p}}\right\}$ [-]",
                    r"$\mathcal{I}m\left\{V_{\text{p}}\right\}$ [-]"]
        _, ax = give_me_an_ax(figshape = (2, 1), figsize = (6,4))
        for j in range(len(self.theta)):
            ax[0,0].semilogx(self.controls.freq, np.real(self.Vp[j,:]), 
                                label = r"$\theta = {:.1f}$ [$^\circ$]".format(np.rad2deg(self.theta[j])))
            ax[1,0].semilogx(self.controls.freq, np.imag(self.Vp[j,:]))
            ax[0,0].legend()
        xticks = [16, 31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
        xlabels = [str(num) for num in xticks]
        for j in range(2):
            ax[j,0].grid(linestyle = '--')
            ax[j,0].set_ylabel(ylabels[j])
            ax[j,0].set_xlabel("Frequency [Hz]")
            ax[j,0].set_xticks(xticks, xlabels)
            ax[j,0].minorticks_off()
            ax[j,0].set_xlim((self.controls.freq[0], self.controls.freq[-1]))
            ax[j,0].set_ylim((-1, 1))

    def plot_absorption(self, ):
        """
        Plot the sound absorption coefficient as a function of
        frequency for each angle of incidence.
        """
        _, ax = give_me_an_ax(figshape = (1, 1), figsize = (6,3))
        for j in range(len(self.theta)):
            ax[0,0].semilogx(self.controls.freq, np.real(self.alpha[j,:]), 
                            label = r"$\theta = {:.1f}$ [$^\circ$]".format(np.rad2deg(self.theta[j])))
            ax[0,0].legend()
        xticks = [16, 31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
        xlabels = [str(num) for num in xticks]
        ax[0,0].grid(linestyle = '--')
        ax[0,0].set_ylabel(r"$\alpha [-]$")
        ax[0,0].set_xlabel("Frequency [Hz]")
        ax[0,0].set_xticks(xticks, xlabels)
        ax[0,0].minorticks_off()
        ax[0,0].set_xlim((self.controls.freq[0], self.controls.freq[-1]))
        ax[0,0].set_ylim((-0.1, 1.1))
        plt.tight_layout()        
    
    def plot_absorption_theta(self, freq2plot=1000, color='k',
                          linewidth=1.5, linestyle='-', alpha=1.0):
        """
        Plot the sound absorption coefficient as a function of
        the angle of incidence at a selected frequency.

        Parameters
        ----------
        freq2plot : float, optional
            Target frequency, in Hz. The closest available
            frequency is selected. Default is 1000.
        color : str, optional
            Line color. Default is 'k'.
        linewidth : float, optional
            Line width in points. Default is 1.5.
        linestyle : str, optional
            Line style. Default is '-'.
        alpha : float, optional
            Line opacity between 0 and 1. Default is 1.0.

        Returns
        -------
        ax : matplotlib.axes.Axes
            Axes containing the absorption coefficient plot.
        """
        id_f = utils.find_freq_index(self.controls.freq, freq_target = freq2plot)        
        ax = plot_absorption_theta(np.rad2deg(self.theta), self.alpha[:, id_f],
                                   xlim = (0, 90), ylim = (-0.1, 1.1),
                                   color = color, linewidth = linewidth,
                                   linestyle = linestyle, alpha = alpha, 
                                   label = "@ {:.0f} [Hz]".format(self.controls.freq[id_f]))
        plt.tight_layout()
        return ax
        

def kp_rhop_range_study(resist = [3000, 60000], phi = [0.15, 1.0],
                        alpha_inf = [1.0, 3.00], Lam = [50e-6, 300e-6],
                        Lamlfac = [1.01, 3.0], n_samples = 20000,
                        thickness = [2e-3, 20e-2], theta_deg = [0, 75],
                        freq_vec = [125, 250, 500, 1000, 2000, 4000],
                        seed = 242):
    np.random.seed(seed)
    # Air and controls
    air = AirProperties(c0 = 343.0, rho0 = 1.21)
    controls = AlgControls(c0 = air.c0, freq_vec = freq_vec)
    # Sample
    resist_s = np.random.uniform(low = resist[0], high = resist[1], size = n_samples)
    phi_s = np.random.uniform(low = phi[0], high = phi[1], size = n_samples)
    alpha_inf_s = np.random.uniform(low = alpha_inf[0], high = alpha_inf[1], size = n_samples)
    Lam_s = np.random.uniform(low = Lam[0], high = Lam[1], size = n_samples)
    Laml_factor_s = np.random.uniform(low = Lamlfac[0], high = Lamlfac[1], size = n_samples)
    Laml_s = Laml_factor_s * Lam_s
    tp_s = np.random.uniform(low = thickness[0], high = thickness[1], size = n_samples)
    theta_deg_s = np.random.uniform(low = theta_deg[0], high = theta_deg[1], size = n_samples)
    
    # Loop
    k_p = np.zeros((n_samples, len(controls.freq)), dtype = complex)
    rho_p = np.zeros((n_samples, len(controls.freq)), dtype = complex)
    beta = np.zeros((n_samples, len(controls.freq)), dtype = complex)
    for jm in range(n_samples):
        material = PorousAbsorber(air, controls)
        #material.miki(resistivity=resist)
        material.jcal(resistivity = resist_s[jm], porosity = phi_s[jm], 
                      tortuosity = alpha_inf_s[jm], lam = Lam_s[jm], lam_l = Laml_s[jm])
        k_p[jm, :] = material.kp/controls.k0 # Normalized
        rho_p[jm, :] = material.rhop/air.rho0 # Normalized
        
        # surface admittance
        Zs, _, _ = material.layer_over_rigid(thickness = tp_s[jm], theta = theta_deg_s[jm])
        beta[jm, :] = (air.rho0*air.c0) / Zs
    return k_p, rho_p, beta

def kp_rhop_range_study_del(resist = [3000, 60000], n_samples = 20000,
                        thickness = [2e-3, 20e-2], theta_deg = [0, 75],
                        freq_vec = [125, 250, 500, 1000, 2000, 4000],
                        seed = 242):
    np.random.seed(seed)
    # Air and controls
    air = AirProperties(c0 = 343.0, rho0 = 1.21)
    controls = AlgControls(c0 = air.c0, freq_vec = freq_vec)
    # Sample
    resist_s = np.random.uniform(low = resist[0], high = resist[1], size = n_samples)
    tp_s = np.random.uniform(low = thickness[0], high = thickness[1], size = n_samples)
    theta_deg_s = np.random.uniform(low = theta_deg[0], high = theta_deg[1], size = n_samples)
    
    # Loop
    k_p = np.zeros((n_samples, len(controls.freq)), dtype = complex)
    rho_p = np.zeros((n_samples, len(controls.freq)), dtype = complex)
    beta = np.zeros((n_samples, len(controls.freq)), dtype = complex)
    for jm in range(n_samples):
        material = PorousAbsorber(air, controls)
        material.delany_bazley(resistivity = resist_s[jm])
        k_p[jm, :] = material.kp/controls.k0 # Normalized
        cp_miki = controls.w/material.kp
        rhop_miki = material.Zp/cp_miki
        rho_p[jm, :] = rhop_miki/air.rho0 # Normalized
        # surface admittance
        Zs, _, _ = material.layer_over_rigid(thickness = tp_s[jm], theta = theta_deg_s[jm])
        beta[jm, :] = (air.rho0*air.c0) / Zs
    return k_p, rho_p, beta

def kp_rhop_range_study_miki(resist = [3000, 60000], n_samples = 20000,
                        thickness = [2e-3, 20e-2], theta_deg = [0, 75],
                        freq_vec = [125, 250, 500, 1000, 2000, 4000],
                        seed = 242):
    np.random.seed(seed)
    # Air and controls
    air = AirProperties(c0 = 343.0, rho0 = 1.21)
    controls = AlgControls(c0 = air.c0, freq_vec = freq_vec)
    # Sample
    resist_s = np.random.uniform(low = resist[0], high = resist[1], size = n_samples)
    tp_s = np.random.uniform(low = thickness[0], high = thickness[1], size = n_samples)
    theta_deg_s = np.random.uniform(low = theta_deg[0], high = theta_deg[1], size = n_samples)
    
    # Loop
    k_p = np.zeros((n_samples, len(controls.freq)), dtype = complex)
    rho_p = np.zeros((n_samples, len(controls.freq)), dtype = complex)
    beta = np.zeros((n_samples, len(controls.freq)), dtype = complex)
    for jm in range(n_samples):
        material = PorousAbsorber(air, controls)
        material.miki(resistivity = resist_s[jm])
        k_p[jm, :] = material.kp/controls.k0 # Normalized
        cp_miki = controls.w/material.kp
        rhop_miki = material.Zp/cp_miki
        rho_p[jm, :] = rhop_miki/air.rho0 # Normalized
        # surface admittance
        Zs, _, _ = material.layer_over_rigid(thickness = tp_s[jm], theta = theta_deg_s[jm])
        beta[jm, :] = (air.rho0*air.c0) / Zs
    return k_p, rho_p, beta

def get_min_kp_rhop(k_p, rho_p):
    min_kp_r = np.amin(np.real(k_p), axis = 0)
    min_kp_i = np.amin(np.imag(k_p), axis = 0)
    min_rhop_r = np.amin(np.real(rho_p), axis = 0)
    min_rhop_i = np.amin(np.imag(rho_p), axis = 0)
    lower_bounds = np.array([min_kp_r, min_kp_i, min_rhop_r, min_rhop_i])
    return lower_bounds 

def get_max_kp_rhop(k_p, rho_p):
    max_kp_r = np.amax(np.real(k_p), axis = 0)
    max_kp_i = np.amax(np.imag(k_p), axis = 0)
    max_rhop_r = np.amax(np.real(rho_p), axis = 0)
    max_rhop_i = np.amax(np.imag(rho_p), axis = 0)
    upper_bounds = np.array([max_kp_r, max_kp_i, max_rhop_r, max_rhop_i])
    return upper_bounds

def get_min_beta(beta):
    min_beta_r = np.amin(np.real(beta), axis = 0)
    min_beta_i = np.amin(np.imag(beta), axis = 0)
    lower_bounds = np.array([min_beta_r, min_beta_i])
    return lower_bounds 

def get_max_beta(beta):
    max_beta_r = np.amax(np.real(beta), axis = 0)
    max_beta_i = np.amax(np.imag(beta), axis = 0)
    lower_bounds = np.array([max_beta_r, max_beta_i])
    return lower_bounds 

