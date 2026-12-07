Sound fields above infinite samples
===================================

.. automodule:: pyacousim.field_inf_sample
   :no-members:

Locally reacting surface
------------------------

.. autoclass:: pyacousim.LRInfSph
   :members:
   :member-order: bysource
   :exclude-members: _p_mult

Non-locally reacting layer
--------------------------

.. autoclass:: pyacousim.NLRInfSph
   :members:
   :member-order: bysource
   :show-inheritance:

   The auxiliary methods for impedance calculation, noise addition,
   spectral plotting and saving/loading are inherited from
   :class:`pyacousim.LRInfSph`.