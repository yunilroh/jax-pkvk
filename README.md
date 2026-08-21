# Quantitative Modeling Identifies Optimal Dual bNAb Dosing to Prolong ART-Free HIV-1 Remission

> Y. Roh, I.H. Jung, K.S. Kim. "Optimal Dual bNAb Dosing Strategy for Prolonging ART-Free HIV-1 Remission using Quantitative Modeling."
> *npj Syst Biol Appl* (**submitted**).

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
python -m scripts.check_halflife
python -m scripts.check_survival
```

Monolix scripts and results are in the `monolix/` directory. To reproduce Table S2 metrics, run from the `jax-pkvk/monolix/results/` directory.

```bash
python compare_runs.py
```

## License

This code is provided for academic use. See LICENSE for details.
