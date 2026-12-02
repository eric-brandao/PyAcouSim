Installation
============

Development environment
-----------------------

PyAcouSim is developed using Python 3.12.

For local development, activate the shared Conda environment::

    conda activate pyacou-dev

Install PyAcouCore in editable mode::

    python -m pip install -e ../PyAcouCore

From the PyAcouSim repository root, install the package
in editable mode::

    python -m pip install -e ".[dev]"

Verify the installation::

    python -c "from pyacousim import PorousAbsorber"