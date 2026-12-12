# sdiep-schur

Code, numerical results and figures for Tomasz Kania’s paper [*Dimension-dependent bounds for the SDIEP via phase optimisation and Paley-type constructions*](paper/main_clean.pdf).

Given a list of real eigenvalues starting with 1, the package constructs a symmetric matrix with unit row and column sums. It computes the least entry and applies the matrix to vectors without storing a dense array. The [worked notebook](notebooks/realisations.ipynb) starts with two matrices of order six that have the same eigenvalues. Only one of them is doubly stochastic.

## Which construction should I use?

For a Suleĭmanova list $(1,-x_1,\ldots,-x_{n-1})$, let $x_i\geq 0$, $T=1-\sum_i x_i\geq 0$ and $z=\min_i x_i$.

| Goal | Class or function | Main operation |
|---|---|---|
| Choose the basis from the spectrum | [`AdaptiveSchurOperator`](src/sdiep_schur/assignment.py) | Hartley transform and Schur–Horn rotations |
| Keep a prescribed cycle or Sylvester basis | [`SchurOperator`](src/sdiep_schur/matrix_free.py) | Real FFTs or a fast Walsh–Hadamard transform |
| Solve a personalised PageRank problem | [`SchurOperator.pagerank`](src/sdiep_schur/matrix_free.py) | Apply a rational function of the prescribed spectrum |
| Inspect the actual basis or a small dense matrix | [`CycleBasis`, `PhaseOptimisedCycleBasis`, `WalshHadamardBasis`, `PaleyHadamardBasis`](src/sdiep_schur/bases.py) | Dense reference construction |

The adaptive method accepts the secondary eigenvalues in any order. Setup and each product require $O(n\log n)$ operations and $O(n)$ storage. In exact arithmetic it gives the following scaled minima.

| Order | $n\min_{i,j}P_{ij}$ | Sharp lower threshold on $T$ guaranteeing success for every list |
|---|---|---|
| Even | $T$ | $0$ |
| Odd | $(nT-1)/(n-1)+z$ | $1/n$ |

An individual odd-order list can succeed below the threshold. A negative minimum rules out that particular matrix. To conclude that the list itself is impossible requires a separate argument.

The function sdiep_schur.trace_threshold(n) gives the sharp guarantee in the last column.

## Getting started

Use Python 3.11 or later. Run the commands from the repository root. The scripts and notebook locate the source tree themselves. To use them without installing the package, install the dependencies in your environment.

```bash
python -m pip install "numpy>=1.26" "pandas>=2.1" "matplotlib>=3.8" "pytest>=8" jupyter
python -m pytest
jupyter lab notebooks/realisations.ipynb
```

For imports from any directory, install the package in editable mode with `python -m pip install -e ".[test,repro]"`. The following example also runs directly from the repository root.

```python
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path("src").resolve()))
from sdiep_schur.assignment import AdaptiveSchurOperator
from sdiep_schur.matrix_free import SchurOperator

lam = np.array([1.0, -0.75, -0.125, -0.125, 0.0, 0.0])
op = AdaptiveSchurOperator(lam)
np.testing.assert_allclose(op.matvec(np.ones(6)), 1.0, atol=1e-14)
print(op.scaled_min_entry())                         # zero up to round-off
print(6 * SchurOperator(lam, "phase").min_entry())   # about -0.541266
```

For these spectra the minimum occurs on the diagonal. The adaptive operator reconstructs it from the computed rotations. For a prescribed basis, `min_entry()` uses the diagonal when the secondary eigenvalues are non-positive. The independent `kernel_minimum()` method checks the whole matrix through one Walsh kernel or two cycle kernels. Small computed values of either sign near an exact zero may arise from floating-point round-off. The scripts retain these values in the CSV files.

### Eigenvalue order and PageRank

For `SchurOperator`, the first eigenvalue belongs to the constant vector. The remaining entries are assigned to columns in the same order as in the dense reference implementations.

| Basis argument | Column order | Alternating column, zero-based |
|---|---|---|
| `"walsh"` | Natural Sylvester order, with $n$ a power of two | $1$ |
| `"canonical"` | Hartley frequencies $1,\ldots,n-1$ | $n/2$ for even $n$ |
| `"phase"` | Sine and cosine pairs in increasing frequency, then the alternating column in even order | $n-1$ for even $n$ |

The PageRank examples use the column convention $x_{k+1}=cPx_k+(1-c)v$ with $v$ a probability vector. For $0<c<1$ the direct solution multiplies the spectral coefficients by $(1-c)/(1-c\lambda_j)$. At $c=1$ the method returns the uniform consensus limit if the non-Perron eigenvalues all have modulus below one. It rejects signed transition matrices outside a round-off tolerance.

In the large runs, the eigenvalue $-0.8$ belongs to the alternating column and the remaining non-Perron eigenvalues have total absolute mass $0.05$. This placement gives $n\min P\geq 1-0.8-2\cdot0.05=0.1$. The scripts check the actual minimum before starting each iteration.

## Reproducing the experiments

### Small runs

The following commands write to `build/` and leave the archived numerical results untouched.

```bash
python scripts/check_assignment.py
python scripts/large_scale_experiments.py
python scripts/plot_large_scale.py --out-dir build/quick --figure-dir build/quick
```

### Full runs

The full commands replace the corresponding CSVs and figures. The largest cases require several GiB of working memory. To use the recorded experiments without rerunning them, see [the data directory](data/) and [the figures](paper/figures/).

| Files | Experiment | Largest order for the matrix-free runs |
|---|---|---|
| `exp1`–`exp5`, `supp_thresholds` | Coherence, random lists, sharpness, dense timings and threshold asymptotics | — |
| `exp6`–`exp7` | Reversible chains and average consensus | — |
| `exp8` | Dense cross-checks, kernel and diagonal minima | $2^{24}$ for Walsh and $10^7$ for cycles |
| `exp9` | PageRank, consensus and uniform teleportation | $2^{24}$ for Walsh and $10^7$ for cycles |
| `exp10` | Adaptive realisations at the sharp thresholds | $1{,}000{,}000$ and $1{,}000{,}001$ |

The recorded Python environment is listed in [requirements-paper.txt](requirements-paper.txt). The Linux commands below use the optional single-threaded C++ Walsh transform used for the reported large timings. The script tests the compiled transform against the NumPy version before using it. To use NumPy alone, skip compilation and omit `--fwht-lib ./fwht.so`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/reproduce_paper.py
g++ -O3 -march=native -std=c++17 -fPIC -shared scripts/fwht.cpp -o fwht.so
python scripts/large_scale_experiments.py --full --fwht-lib ./fwht.so
python scripts/plot_large_scale.py
python scripts/check_assignment.py --full
```

The large-scale driver accepts `--only validate`, `--only min`, `--only pagerank` and `--only repair`. Each order has its own random stream. The cycle minimum tests use the same draws paired by frequency in both bases. The tests of the adaptive method include a single spike, equal weights on a prefix, a flat list, a Dirichlet draw and an infeasible order-three example.

**Timing conventions.** The kernel and diagonal timings are the fastest of three complete calls including operator setup. The dense reference starts from a precomputed basis. The PageRank CSV records one direct solve, the total iteration time including error norms, and the mean cost per step. The adaptive checks record setup and one product separately. Elapsed times depend on the machine, compiler and numerical libraries. The plotted timings and the paper tables describe the archived run.

## Manuscript and licence

Build the [LaTeX source](paper/main_clean.tex) with a TeX distribution containing AMS classes, Latin Modern and the packages listed in the preamble.

```bash
latexmk -pdf -cd paper/main_clean.tex
```

The code is distributed under [GPL-3.0-or-later](LICENSE). See [CITATION.cff](CITATION.cff) for citation information.
