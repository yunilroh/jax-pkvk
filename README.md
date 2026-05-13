# Quantitative Modeling Identifies Optimal Dual bNAb Dosing to Prolong ART-Free HIV-1 Remission


## Installation

Requires Python 3.10+ with JAX.

```bash
pip install -r requirements.txt
```

## Reproducing Results

All figures are generated via scripts. Run from the `jax-pkvk/` directory.

```bash
python -m scripts.run_reconstruction
python -m scripts.run_characteristics
python -m scripts.run_schedules
python -m scripts.run_virtual
```

## License

This code is provided for academic use. See LICENSE for details.
