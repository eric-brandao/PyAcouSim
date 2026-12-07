import matplotlib.pyplot as plt
import numpy as np
from pyacoucore import ControlsAir, Source, Receiver
from pyacousim import PorousAbsorber, dDCIM

#%% Controls and material]
controls = ControlsAir(c0 = 343, rho0 = 1.21, 
                       freq_init = 100.0, freq_end = 4000.0, freq_step = 25)

material = PorousAbsorber(controls)
material.jca(resistivity = 10000.0, porosity = 0.99, tortuosity = 1.00, 
            lam = 300e-6, lam_l = 600e-6)
material.layer_over_rigid(thickness = 50e-3, theta = np.deg2rad([0]))


#%% Source and receivers
source = Source(coord_cart = [0, 0, 0.3])
receivers = Receiver()
receivers.double_planar_array(x_len = 0.65, n_x = 11, y_len=0.57, n_y=10, zr=0.02, dz=0.02)

#%% dDCIM
field = dDCIM(controls = controls, material = material, 
                         source = source, receivers = receivers,
                         T0 = 7.5, dt = 0.1, tol = 1e-10, gamma=1.0)
#field.predict_p_spk_lr()
field.predict_p_spk_nlr_layer()
field.predict_uz_spk_nlr_layer()
field.add_noise(snr = 30)
field.plot_pressure_magnitude(nrows=7, ncols=7, figsize = (12,9))
field.plot_uz_magnitude(nrows=7, ncols=7, figsize = (12,9))
plt.show()

