import matplotlib.pyplot as plt
import numpy as np
from pyacoucore import ControlsAir, Source, Receiver
from pyacousim import PorousAbsorber, dDCIM, NLRInfSph

#%% Controls and material]
controls = ControlsAir(c0 = 343, rho0 = 1.21, 
                       freq_init = 100.0, freq_end = 1000.0, freq_step = 100)

material = PorousAbsorber(controls)
material.jca(resistivity = 10000.0, porosity = 0.99, tortuosity = 1.00, 
            lam = 300e-6, lam_l = 600e-6)
material.layer_over_rigid(thickness = 50e-3, theta = np.deg2rad([0]))

#%% Source and receivers
source = Source(coord_cart = [0, 0, 0.3])
receivers = Receiver(coord=[0,0,0])
receivers.planar_array(x_len=0.6, n_x=6, y_len=0.6, n_y=6, zr=0.1)

#%% 
field = NLRInfSph(controls, material, source, receivers)
field.predict_p_spk(upper_int_limit = 20)
field.predict_uz_spk(upper_int_limit = 20)
# #field.plot_pressure_magnitude(nrows=3, ncols=3, figsize = (9,5))
field.plot_scene()

#%% dDCIM
field_dDCIM = dDCIM(controls = controls, material = material, 
              source = source, receivers = receivers,
              T0 = 7.5, dt = 0.1, tol = 1e-10, gamma=1.0)
field_dDCIM.predict_p_spk_nlr_layer()
field_dDCIM.predict_uz_spk_nlr_layer()

#%% Error metric
nmse_p = np.linalg.norm(field.pres_mtx - field_dDCIM.pres_mtx, axis = 0)/np.linalg.norm(field.pres_mtx, axis = 0)
nmse_uz = np.linalg.norm(field.uz_mtx - field_dDCIM.uz_mtx, axis = 0)/np.linalg.norm(field.uz_mtx, axis = 0)

plt.figure(figsize = (6,3))
plt.loglog(controls.freq, nmse_p, '-m', label = 'NMSE (p)')
plt.loglog(controls.freq, nmse_uz, '-b', label = 'NMSE (uz)')
plt.legend()
plt.grid(linestyle = '--')
plt.xlabel("Frequency [Hz]")
plt.ylabel("NMSE [-]")
plt.title("NMSE: numerical integration vs. dDCIM")
plt.ylim((1e-12, 1e0))
plt.tight_layout()
plt.show()

#Zs_mat = material.Zs.flatten()/(controls.rho0*controls.c0)
#Zs = (field.pres_mtx / field.uz_mtx).flatten()

#zs_nmse_re = np.linalg.norm(np.real(Zs_mat) - np.real(Zs))/np.linalg.norm(np.real(Zs))
#zs_nmse_im = np.linalg.norm(np.imag(Zs_mat) - np.imag(Zs))/np.linalg.norm(np.imag(Zs))


#plt.figure(figsize = (6,3))
#plt.semilogx(controls.freq, np.real(Zs_mat))
#plt.semilogx(controls.freq, np.real(Zs))
#plt.semilogx(controls.freq, np.imag(Zs_mat))
#plt.semilogx(controls.freq, np.imag(Zs))
#print("NMSE Zs: {}".format(zs_nmse_re+1j*zs_nmse_im))


