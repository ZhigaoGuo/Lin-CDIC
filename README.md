# Lin-CDIC: Linear Causal Discovery with Interventional Constraints

Official code and data for the paper:

> Zhigao Guo and Feng Dong. **Linear Causal Discovery with Interventional Constraints.**  
> *Machine Learning*, 115, Article 35, 2026.  
> DOI: [10.1007/s10994-026-06998-z](https://doi.org/10.1007/s10994-026-06998-z)

## Overview

Lin-CDIC incorporates **interventional constraints** into linear causal discovery. Unlike interventional data, which require actively manipulating variables, interventional constraints encode qualitative prior knowledge about total causal effects. Examples include:

- `PIP3 activates Akt`, represented as `T(PIP3, Akt) > 0`;
- `PKA inhibits P38`, represented as `T(PKA, P38) < 0`.

For a linear structural equation model with weighted adjacency matrix `W`, the total-effect matrix is computed as

```text
T = (I - W)^(-1) - I.
```

The method uses a two-stage optimization procedure:

1. learn an initial linear DAG using a NOTEARS-style augmented-Lagrangian optimization;
2. refine the model using SLSQP while enforcing acyclicity and the supplied interventional constraints.

The repository also includes a path-constrained baseline, Lin-CD-Path, for comparison.

## Repository contents

| File | Description |
| --- | --- |
| `Sachs-effectiveness-exp.ipynb` | Effectiveness experiment on the Sachs observational data using three known interventional constraints. |
| `Sachs-robustness-exp.ipynb` | Robustness experiment with correct and deliberately incorrect interventional constraints. |
| `Sachs-generalization-exp.ipynb` | Generalization experiment over combinations of known Sachs constraints. |
| `cdic_2025.py` | Lin-CDIC constrained optimization, total-effect constraints, and feasibility checks. |
| `cdic_Reach.py` | Lin-CD-Path baseline using causal reachability/path constraints. |
| `notears_linear.py` | Linear NOTEARS-style initialization and weighted-DAG estimation. |
| `functions_2025.py` | Utilities for total causal effects, constraint selection, optimization, and evaluation. |
| `functions_v2.py` | Additional causal-pair generation and evaluation utilities used by the notebooks. |
| `sachs.txt` | Observational Sachs protein-signaling dataset used in the real-world experiments. |

## Sachs experiments

The paper uses the observational subset of the Sachs dataset, containing 853 samples over 11 phosphorylated proteins and phospholipids. The benchmark graph contains 20 directed edges.

Eight literature-supported interactions are considered:

| Prior causal interaction | Interventional constraint |
| --- | --- |
| PKC activates Jnk | `T(PKC, Jnk) > 0` |
| PKC activates P38 | `T(PKC, P38) > 0` |
| PIP3 activates Akt | `T(PIP3, Akt) > 0` |
| PKA inhibits P38 | `T(PKA, P38) < 0` |
| PKA inhibits Raf | `T(PKA, Raf) < 0` |
| Raf activates Erk | `T(Raf, Erk) > 0` |
| Raf activates Mek | `T(Raf, Mek) > 0` |
| Mek activates Erk | `T(Mek, Erk) > 0` |

The notebooks compare:

- **NOTEARS**: causal discovery without prior constraints;
- **Lin-CD-Path**: causal discovery with structural path constraints;
- **Lin-CDIC**: causal discovery with signed total-effect constraints.

Reported metrics include FDR, TPR, FPR, SHD, SID, the number of learned edges, total causal effects, and runtime.

## Installation

Clone the repository and create a Python environment:

```bash
git clone https://github.com/ZhigaoGuo/Lin-CDIC.git
cd Lin-CDIC
python -m venv .venv
```

Activate it in Git Bash on Windows:

```bash
source .venv/Scripts/activate
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install the packages used by the current implementation:

```bash
python -m pip install --upgrade pip
pip install numpy scipy matplotlib seaborn graphviz pillow ipython jupyter pydoe lingam
```

The Graphviz system executable is also required for graph rendering. See the [Graphviz download page](https://graphviz.org/download/) for installation instructions.

## Important compatibility check

Before running the notebooks, check the following local imports:

1. The notebooks currently contain:

   ```python
   from linear import notears_linear
   ```

   while this repository contains `notears_linear.py`. Change the import to:

   ```python
   from notears_linear import notears_linear
   ```

2. Several files import `utils`, but `utils.py` is not currently included in the repository listing. Add the compatible NOTEARS utility module containing functions such as `is_dag`, or update these imports to point to the equivalent local implementation.

These two checks are required to avoid `ModuleNotFoundError` when reproducing the experiments from a fresh clone.

## Running the experiments

Start Jupyter from the repository root so that `sachs.txt` and the Python modules are available through relative paths:

```bash
jupyter notebook
```

Run the notebooks in the following suggested order:

1. `Sachs-effectiveness-exp.ipynb`
2. `Sachs-robustness-exp.ipynb`
3. `Sachs-generalization-exp.ipynb`

Use **Kernel -> Restart Kernel and Run All Cells** to reproduce each notebook from a clean state. The constrained optimization is non-convex and may be computationally expensive. Results and runtimes can vary with the software environment, solver behavior, and random selections unless all random seeds are fixed.

## Method limitations

The current implementation assumes a linear acyclic structural equation model. The constrained problem is non-convex, so a globally optimal solution is not guaranteed. The paper also reports increasing computational cost as more constraints are added and possible convergence to local optima when the number of interventional constraints exceeds five.

## Citation

If you use this repository, please cite:

```bibtex
@article{guo2026linear,
  title   = {Linear Causal Discovery with Interventional Constraints},
  author  = {Guo, Zhigao and Dong, Feng},
  journal = {Machine Learning},
  volume  = {115},
  pages   = {35},
  year    = {2026},
  doi     = {10.1007/s10994-026-06998-z},
  url     = {https://doi.org/10.1007/s10994-026-06998-z}
}
```

## Data and acknowledgements

The Sachs data originate from the protein-signaling study by Sachs et al. (2005). Users should cite the original dataset when using it in subsequent work.

This work was supported by the UK Engineering and Physical Sciences Research Council (EPSRC) under grant EP/X029778/1, *Causal Counterfactual Visualisation for Human Causal Decision Making - A Case Study in Healthcare*.

## License

The associated article is published under the Creative Commons Attribution 4.0 International License. No separate software license is currently included in this repository; therefore, reuse of the source code is not automatically covered by the article's license. Please contact the authors or add an explicit software license before redistribution.
