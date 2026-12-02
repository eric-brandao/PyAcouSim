# PyAcouSim

Python tools for acoustic forward modelling and simulation.

PyAcouSim is part of a collection of Python packages developed for computational acoustics, alongside PyAcouCore and PyAcouInv.

## Current functionality

- Equivalent fluid modelling of porous materials.
- Delany–Bazley, Miki and Johnson–Champoux–Allard models.
- Surface impedance, reflection and absorption coefficient calculations.
- Sound field prediction using the direct discrete complex image method (dDCIM).
- Locally and non-locally reacting surface models.

## Development installation

PyAcouSim requires Python 3.12 or later and PyAcouCore.

Install PyAcouCore before installing PyAcouSim in editable mode:

```bash
python -m pip install -e ".[dev]"
```

## Documentation

The API documentation is generated using Sphinx.

```bash
python -m sphinx -b html docs docs/_build/html
```

## Development status

PyAcouSim is under active development. New acoustic forward models and simulation tools will be progressively incorporated.

## License

MIT License.