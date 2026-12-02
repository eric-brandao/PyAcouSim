import matplotlib.pyplot as plt
import numpy as np
from pyacoucore import ControlsAir
from pyacousim import PorousAbsorber
#%% 
controls = ControlsAir(c0 = 343, rho0 = 1.21, 
                       freq_init = 100.0, freq_end = 10000.0, freq_step = 10)

material = PorousAbsorber(controls)
material.jca(resistivity = 10000.0, porosity = 0.99, tortuosity = 1.00, 
            lam = 300e-6, lam_l = 600e-6)
material.layer_over_rigid(thickness = 50e-3, theta = np.deg2rad(np.arange(0,90,15)))
material.layer_over_airgap(thick_sample = 50e-3, thick_gap = 50e-3, theta = 0.0)
#%%
material.plot_Zp(normalize = True)
material.plot_kp(normalize = False)

material.plot_zs()
material.plot_vp()
material.plot_absorption()
material.plot_absorption_theta(freq2plot = 1000, color = 'b')
plt.show()