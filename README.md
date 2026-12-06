# Approximating the Softmax Kernel on Bounded Domains — numerical validation

Code accompanying the paper

> **A. Rahaman (2026).** *Approximating the Softmax Kernel on Bounded Domains: Minimax Rank and Sharp Random-Feature Complexity.*

The single script `softmax_kernel_checks.py` produces every number reported in
Section 8 of the paper (Tables 2–8 and the values quoted in the text). It checks
the closed-form expressions and constants of Sections 4–7 with mpmath at 40
digits and NumPy in double precision. Every assertion in the script passes.

No data are used.

## Quick start

```bash
git clone https://github.com/asif1424/softmax-kernel.git
cd softmax-kernel
pip install -r requirements.txt
python softmax_kernel_checks.py
```

The full run takes about **4 minutes** on 2 CPU cores and needs under 1 GB of memory.
The printed output should match [`expected_output.txt`](expected_output.txt), and
the file `numerics.json` it writes should match the copy in this repository.

## Contents

| File | Description |
|---|---|
| `softmax_kernel_checks.py` | Validation script (Parts 1–3 below) |
| `expected_output.txt` | Console output of the verified run |
| `numerics.json` | Machine-readable results of Part 3 |
| `requirements.txt` | Python dependencies |
| `CITATION.cff` | Citation metadata |
| `LICENSE` | MIT licence |

## What the script checks

**Part 1 — spectral formulas and minimax bounds** (mpmath, 40 digits)

| Check | Paper |
|---|---|
| Eigenvalue formula (10) against Funk–Hecke quadrature, relative error < 10⁻¹² | Lemma 6.1 |
| Dimension formulas N(d, n) and D_g(d) | Section 3 |
| Trace identity Σ N(d,n) λₙ² = λ₀(2β, d) | Section 6.1 |
| Strict decrease of λₙ and the Bessel bounds (11) | Lemma 6.1 |
| Chebyshev tail bound (15) | Theorem 6.3 |
| Uniform error of the Chebyshev truncation equals U_g(β) | Theorem 6.3, Section 8 |
| Ratio U_g / ℓ_g and its limit C_d | Corollary 6.4, **Table 4** |
| √(d′+1−r) λ₁ > β/√(2d′) for d′ ≤ 1000, β ≤ 50 | Corollary 6.6(i) |

**Part 2 — Monte Carlo checks** (NumPy, seed 20261112)

| Check | Paper |
|---|---|
| Mean, variance, relative variance and covariance, 4×10⁶ draws | Proposition 4.1, **Table 2** |
| Exact moments σ²_D, σ²_S, K₀² of the extremal configuration | Theorem 7.6, **Table 7** |
| Paley–Zygmund constants (0.06630, 0.03296 > 1/40, ratio ≥ 1.403) | Proof of Theorem 7.6 |
| Attention lower bound: simulated median error and event frequency | Theorem 7.6, **Table 8** |
| Asymptotic median (17), column "theory" | Proposition 7.9, **Table 8** |

**Part 3 — tables and stability check** (NumPy, seed 7)

| Check | Paper |
|---|---|
| Two-sided minimax bounds τ_g ≤ e_{D_g(d)}(S) ≤ U_g | Corollary 6.4, **Table 3** |
| Random features against the minimax rate, d = 3, β = 2 | **Table 5** |
| Sufficient number of features: Theorem 5.1(a) vs Hoeffding | Theorem 5.1, Remark 5.3, **Table 6** |
| Centring identity and stability bound, 2×10⁴ random instances (max ratio 0.975) | Lemma 7.1, Theorem 7.2 |

## Reproducibility

- All random numbers come from `numpy.random.default_rng` with fixed seeds
  (20261112 for Part 2, 7 for Part 3), so the output is deterministic.
- Verified with Python 3.13, NumPy 2.5.3 and mpmath 1.4.1.

## Citation

If you use this code, please cite the paper. GitHub shows a **Cite this
repository** button generated from `CITATION.cff`.

```bibtex
@article{rahaman2026softmax,
  author = {Rahaman, Asifur},
  title  = {Approximating the Softmax Kernel on Bounded Domains: Minimax Rank and Sharp Random-Feature Complexity},
  year   = {2026}
}
```

## Licence

MIT — see [`LICENSE`](LICENSE).
