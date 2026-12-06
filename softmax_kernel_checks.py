# -*- coding: utf-8 -*-
"""softmax_kernel_checks.py

Numerical validation for

    A. Rahaman, "Approximating the Softmax Kernel on Bounded Domains:
    Minimax Rank and Sharp Random-Feature Complexity" (2026).

Produces every number reported in Section 8 of the paper (Tables 2-8 and the
in-text values). Every assertion in the script must pass.

    Part 1  spectral formulas and minimax bounds   (mpmath, 40 digits)
    Part 2  Monte Carlo checks                     (NumPy, seed 20261112)
    Part 3  tables and stability check             (NumPy, seed 7)

Usage:
    python softmax_kernel_checks.py

Outputs (written to the current directory):
    numerics.json   minimax table, C_d, random-feature errors, sufficient m,
                    stability ratio (Part 3)
    attn_rows.npy   rows of Table 8 (Part 2)

Runtime: about 4 minutes on 2 CPU cores.
"""

import mpmath as mp
from math import comb

mp.mp.dps = 40

r"""### Spherical-harmonic dimensions $N(d,n)$, $D_g(d)$ (Section 3) and eigenvalues $\lambda_n$ (Lemma 6.1)"""

def N(d, n):
    """dimension of spherical harmonics of degree n on S^{d-1}"""
    if n == 0:
        return 1
    if d == 2:
        return 2
    return comb(n + d - 1, d - 1) - (comb(n + d - 3, d - 1) if n >= 2 else 0)


def D(d, g):
    return sum(N(d, n) for n in range(g + 1))


def lam(n, beta, d):
    nu = mp.mpf(d) / 2 - 1
    return mp.gamma(mp.mpf(d) / 2) * (2 / mp.mpf(beta)) ** nu * mp.besseli(n + nu, beta)


def lam_quad(n, beta, d):
    """Funk-Hecke by direct quadrature."""
    if d == 2:
        return mp.quad(lambda th: mp.exp(beta * mp.cos(th)) * mp.cos(n * th), [0, mp.pi]) / mp.pi
    a = mp.mpf(d - 2) / 2
    def geg(k, t):
        if k == 0:
            return mp.mpf(1)
        p0, p1 = mp.mpf(1), 2 * a * t
        for j in range(2, k + 1):
            p0, p1 = p1, (2 * t * (j + a - 1) * p1 - (j + 2 * a - 2) * p0) / j
        return p1
    c1 = geg(n, mp.mpf(1))
    w = lambda t: (1 - t * t) ** (mp.mpf(d - 3) / 2)
    num = mp.quad(lambda t: mp.exp(beta * t) * geg(n, t) / c1 * w(t), [-1, 0, 1])
    den = mp.quad(w, [-1, 0, 1])
    return num / den

"""### Eigenvalue formula vs Funk–Hecke quadrature (Lemma 6.1)"""

print("== Funk-Hecke eigenvalue formula vs quadrature ==")
for d in (2, 3, 4, 5, 8):
    for beta in (0.5, 2.0, 5.0):
        for n in (0, 1, 2, 5):
            a, b = lam(n, beta, d), lam_quad(n, beta, d)
            assert abs(a - b) < 1e-12 * max(1, abs(a)), (d, beta, n, a, b)
print("ok")

"""### Dimension formulas (Section 3)"""

print("== multiplicity / dimension formulas ==")
for d in range(2, 9):
    for g in range(0, 8):
        closed = comb(d + g - 1, g) + (comb(d + g - 2, g - 1) if g >= 1 else 0)
        assert D(d, g) == closed, (d, g, D(d, g), closed)
        if d >= 3:
            n = g
            alt = (2 * n + d - 2) * comb(n + d - 3, n) // (d - 2)
            assert N(d, n) == alt, (d, n)
print("ok")

"""### Trace identity"""

print("== trace identity  sum N lam^2 = lam_0(2 beta) ==")
for d in (2, 3, 6):
    for beta in (0.7, 3.0):
        s = mp.nsum(lambda n: N(d, int(n)) * lam(int(n), beta, d) ** 2, [0, 80])
        assert abs(s - lam(0, 2 * beta, d)) < 1e-20 * s, (d, beta)
print("ok")

r"""### Monotone decrease of $\lambda_n$ (Lemma 6.1)"""

print("== monotone decrease of lam_n in n ==")
for d in (2, 3, 6, 20):
    for beta in (0.1, 1, 4, 30):
        v = [lam(n, beta, d) for n in range(0, 60)]
        assert all(v[i] > v[i + 1] for i in range(len(v) - 1))
print("ok")

"""### Bessel bounds (Lemma 6.1)"""

print("== Bessel bounds ==")
for nu in [0, 0.5, 1, 2.5, 7, 30]:
    for beta in [0.1, 1, 3, 10, 40]:
        I = mp.besseli(nu, beta)
        lo = (mp.mpf(beta) / 2) ** nu / mp.gamma(nu + 1)
        hi = lo * mp.exp(mp.mpf(beta) ** 2 / (4 * (nu + 1)))
        assert lo <= I <= hi, (nu, beta)
# lam_g >= (beta/2)^g / (d/2)_g
for d in (2, 3, 10):
    for beta in (0.3, 2, 9):
        for g in range(0, 12):
            assert lam(g, beta, d) >= (mp.mpf(beta) / 2) ** g / mp.rf(mp.mpf(d) / 2, g)
print("ok")

"""### Chebyshev tail bound (Theorem 6.3)"""

def U(g, beta):
    return 2 * mp.nsum(lambda n: mp.besseli(int(n), beta), [g + 1, mp.inf])


print("== Chebyshev tail bound ==")
for beta in (0.2, 1, 4, 10):
    for g in range(0, 40):
        if 2 * (g + 2) > beta:
            b = 2 * (mp.mpf(beta) / 2) ** (g + 1) / mp.factorial(g + 1) * mp.exp(mp.mpf(beta) ** 2 / (4 * (g + 2))) / (1 - mp.mpf(beta) / (2 * (g + 2)))
            assert U(g, beta) <= b, (beta, g)
print("ok")

"""### Uniform error of the Chebyshev truncation vs $U_g$ (Theorem 6.3)"""

print("== actual sup error of Chebyshev truncation vs U_g ==")
for beta in (1.0, 4.0):
    for g in (1, 3, 6):
        def P(t):
            return mp.besseli(0, beta) + 2 * sum(mp.besseli(n, beta) * mp.chebyt(n, t) for n in range(1, g + 1))
        err = max(abs(mp.exp(beta * t) - P(t)) for t in mp.linspace(-1, 1, 2001))
        print(f"beta={beta} g={g} sup-err={mp.nstr(err, 6)}  U_g={mp.nstr(U(g, beta), 6)}")
        assert err <= U(g, beta) * (1 + 1e-12)

r"""### Ratio $U_g/\ell_g$ and its limit $C_d$ (Corollary 6.4, Table 4)"""

print("== ratio U_g / L_g and its limit C_d ==")
for d in (2, 3, 4, 6, 8):
    Cd = mp.sqrt(2 * mp.factorial(d - 2)) / mp.gamma(mp.mpf(d) / 2)
    for beta in (1.0,):
        out = []
        for g in (5, 20, 80, 320):
            L = mp.sqrt(N(d, g + 1)) * lam(g + 1, beta, d)
            out.append(mp.nstr(U(g, beta) / L, 6))
        print(f"d={d} beta={beta} ratios g=5,20,80,320: {out}  C_d={mp.nstr(Cd, 6)}")

"""### High-dimensional lower bound (Corollary 6.6(i))"""

print("== high-dimensional corollary:  sqrt(d'+1-r) lam_1 > beta/sqrt(2d') for r<=d'/2 ==")
for dp in (2, 3, 5, 10, 50, 200, 1000):
    for beta in (0.01, 0.5, 2, 10, 50):
        r = dp // 2
        val = mp.sqrt(dp + 1 - r) * lam(1, beta, dp)
        assert lam(1, beta, dp) >= mp.mpf(beta) / dp
        assert val > beta / mp.sqrt(2 * dp), (dp, beta)
print("ok")

"""## Part 2: Monte Carlo checks

### Setup and trigonometric estimator
"""

import numpy as np

rng = np.random.default_rng(20261112)


def X(g, u, v):
    return np.exp((u @ u + v @ v) / 2) * np.cos(g @ (u - v))

"""### Mean, variance and covariance (Proposition 4.1, Table 2)"""

print("== mean / variance / covariance identities (MC, 4e6 draws) ==")
d = 5
n = 4_000_000
for trial in range(4):
    u, v, u2, v2 = (rng.normal(size=d) * s for s in (0.5, 0.6, 0.4, 0.7))
    g = rng.normal(size=(n, d))
    a, b = X(g, u, v), X(g, u2, v2)
    z, z2 = u - v, u2 - v2
    env = np.exp((u @ u + v @ v + u2 @ u2 + v2 @ v2) / 2)
    cov_th = env * (0.5 * np.exp(-((z - z2) @ (z - z2)) / 2) + 0.5 * np.exp(-((z + z2) @ (z + z2)) / 2)
                    - np.exp(-(z @ z + z2 @ z2) / 2))
    var_th = 0.5 * np.exp(u @ u + v @ v) * (1 - np.exp(-(z @ z))) ** 2
    k = np.exp(u @ v)
    print(f"mean {a.mean():.5f} vs {k:.5f} | var {a.var():.5f} vs {var_th:.5f} | "
          f"relvar {a.var()/k**2:.5f} vs cosh-1 {np.cosh(z@z)-1:.5f} | cov {np.cov(a,b)[0,1]:.5f} vs {cov_th:.5f}")

"""### Exact moments of the lower-bound configuration (Theorem 7.6, Table 7)"""

print("\n== attention lower-bound configuration: exact moments ==")
c_const = 1 - 2 * np.exp(-2)
for beta in (1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
    s2 = 1 / beta
    c0 = np.sqrt(1 - s2)
    sD = 1 + np.exp(-4 * beta * (1 + c0)) - np.exp(-2 * beta * s2) - np.exp(-2 * beta * (1 + c0) ** 2)
    sS = 1 + np.exp(-4 * beta * (1 + c0)) + np.exp(-2 * beta * s2) + np.exp(-2 * beta * (1 + c0) ** 2) \
        - 4 * np.exp(-2 * beta * (1 + c0))
    K2 = np.exp(-2 * beta * c0)
    assert sD >= c_const - 1e-12, (beta, sD)
    assert sS <= 1.3, (beta, sS)
    assert K2 <= np.exp(2 - 2 * beta) + 1e-15
    print(f"beta={beta}: sigma_D^2/e^2b={sD:.4f} (>= {c_const:.4f}), sigma_S^2/e^2b={sS:.4f} (<=1.3), "
          f"K^2 e^(2b-2)={K2*np.exp(2*beta-2):.4f} (<=1)")

"""### Paley–Zygmund constants (proof of Theorem 7.6)"""

# constants of the Paley-Zygmund argument
theta, t = 0.25, 30.0
pz = (1 - theta) ** 2 / (3 + 4 / c_const)
p0 = pz - 1 / t
print(f"\nPZ prob >= {pz:.5f}; p0 = {p0:.5f} (claim >= 1/40 = {1/40})")
A = theta * c_const / t
print(f"ratio bound: D^2/S^2 >= {A:.6f} / (1.3 + 4e^2 m e^-4b);  4e^2 = {4*np.exp(2):.3f}")
# claim: sqrt(A/(1.3 + 4e^2 x)) >= (1/100) min(1, 1/sqrt(x)) for all x>0
xs = np.logspace(-6, 6, 200001)
lhs = np.sqrt(A / (1.3 + 4 * np.exp(2) * xs))
rhs = 0.01 * np.minimum(1, 1 / np.sqrt(xs))
print("min of lhs/rhs over x:", (lhs / rhs).min())
assert (lhs >= rhs).all()

"""### Attention lower bound: simulation (Theorem 7.6, Table 8)"""

print("\n== attention lower bound: simulation ==")
d = 2


def sim(beta, m, reps=20000):
    rho = np.sqrt(beta)
    s0 = np.sqrt(1 / beta)
    c0 = np.sqrt(1 - 1 / beta)
    q = rho * np.array([1.0, 0.0])
    kp = rho * np.array([-c0, s0])
    km = rho * np.array([-c0, -s0])
    errs = np.empty(reps)
    chunk = max(1, int(2e6 // m))
    done = 0
    while done < reps:
        r = min(chunk, reps - done)
        g = rng.normal(size=(r, m, d))
        Kp = np.exp(beta) * np.cos(g @ (q - kp)).mean(axis=1)
        Km = np.exp(beta) * np.cos(g @ (q - km)).mean(axis=1)
        errs[done:done + r] = np.abs((Kp - Km) / (Kp + Km))
        done += r
    return errs


rows = []
for beta in (1.0, 2.0, 3.0):
    for m in (16, 256, 4096, 65536):
        reps = 20000 if m <= 4096 else 2000
        e = sim(beta, m, reps)
        thr = 0.01 * min(1.0, np.exp(2 * beta) / np.sqrt(m))
        scale = min(1.0, np.exp(2 * beta) / np.sqrt(m))
        rows.append((beta, m, np.median(e), np.median(e) / scale, (e >= thr).mean()))
        print(f"beta={beta} m={m:6d} e^4b={np.exp(4*beta):9.1f} median|err|/Bv={np.median(e):.4f} "
              f"median/min(1,e^2b/sqrt m)={np.median(e)/scale:.3f}  P(err>=thr)={ (e>=thr).mean():.4f}")
np.save("attn_rows.npy", np.array(rows))

r"""### Asymptotic median, closed form (17) (Proposition 7.9, Table 8 column "theory")"""

print("\n== asymptotic median 0.6745 sigma_D / (2 K0 sqrt(m)), in units of B_v ==")
for beta in (1.0, 2.0, 3.0):
    c0 = np.sqrt(1 - 1 / beta)
    sD = 1 + np.exp(-4 * beta * (1 + c0)) - np.exp(-2) - np.exp(-2 * beta * (1 + c0) ** 2)
    sigma_D = np.sqrt(np.exp(2 * beta) * sD)
    K0 = np.exp(-beta * c0)
    for m in (16, 256, 4096, 65536):
        th = 0.6745 * sigma_D / (2 * K0 * np.sqrt(m))
        print(f"beta={beta} m={m:6d} theory={th:.4f}" + ("" if th < 1 else "  (>= 1, not shown in Table 8)"))

"""## Part 3: tables and stability check

### Setup
"""

import json
import numpy as np
import mpmath as mp
from math import comb

mp.mp.dps = 40
rng = np.random.default_rng(7)
out = {}


def N(d, n):
    if n == 0:
        return 1
    if d == 2:
        return 2
    return comb(n + d - 1, d - 1) - (comb(n + d - 3, d - 1) if n >= 2 else 0)


def D(d, g):
    return sum(N(d, n) for n in range(g + 1))


def lam(n, beta, d):
    nu = mp.mpf(d) / 2 - 1
    return mp.gamma(mp.mpf(d) / 2) * (2 / mp.mpf(beta)) ** nu * mp.besseli(n + nu, beta)


def U(g, beta):
    return 2 * mp.nsum(lambda n: mp.besseli(int(n), beta), [g + 1, mp.inf])


def tau(g, beta, d):
    return mp.sqrt(mp.nsum(lambda n: N(d, int(n)) * lam(int(n), beta, d) ** 2, [g + 1, mp.inf]))

"""### Two-sided minimax bounds on the sphere (Corollary 6.4, Table 3)"""

#  Table: two-sided minimax bounds on the sphere
tab = []
for (d, beta) in [(2, 1.0), (3, 1.0), (3, 4.0), (8, 1.0)]:
    for g in (1, 2, 4, 8, 12):
        tab.append(dict(d=d, beta=beta, g=g, rank=D(d, g), lower=float(tau(g, beta, d)),
                        upper=float(U(g, beta)), ratio=float(U(g, beta) / tau(g, beta, d))))
out["minimax_table"] = tab
for r in tab:
    print(r)
out["Cd"] = {d: float(mp.sqrt(2 * mp.factorial(d - 2)) / mp.gamma(mp.mpf(d) / 2)) for d in (2, 3, 4, 8)}
print(out["Cd"])

"""### Random features vs minimax rate (Table 5)"""

#  Figure: rank vs sup error on S^2 (d=3), beta = 2
d, beta = 3, 2.0
rho = np.sqrt(beta)
fig = dict(cheb=[], lower=[], rff=[])
for g in range(0, 13):
    fig["cheb"].append((D(d, g), float(U(g, beta))))
    fig["lower"].append((D(d, g), float(tau(g, beta, d))))


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


P = rho * fib_sphere(1500)
P = np.vstack([P, -P])  # include exact antipodes
Kex = np.exp(P @ P.T)
env = np.exp((P ** 2).sum(1) / 2)
for m in [2 ** k for k in range(1, 14)]:
    sups = []
    for rep in range(15):
        g = rng.normal(size=(m, 3))
        A = P @ g.T
        C, S = np.cos(A) * env[:, None], np.sin(A) * env[:, None]
        Kh = (C @ C.T + S @ S.T) / m
        sups.append(np.abs(Kh - Kex).max())
    fig["rff"].append((2 * m, float(np.median(sups))))
    print("rff", m, np.median(sups), np.median(sups) * np.sqrt(m))
out["figure"] = fig

"""### Sufficient number of features (Theorem 5.1, Remark 5.3, Table 6)"""

#  uniform theorem: numerical value of the sufficient m, old vs new
def m_new(d, beta, eps, delta):
    rho = np.sqrt(beta)
    L = np.exp(beta) * (np.sqrt(d) + 2 * rho + np.sqrt(2 * np.log(2 / delta)))
    v = 0.5 * np.exp(2 * beta) * (1 - np.exp(-4 * beta)) ** 2
    ent = 2 * d * np.log(1 + 8 * rho * L / eps) + np.log(4 / delta)
    return (8 * v / eps ** 2 + 8 * np.exp(beta) / (3 * eps)) * ent


def m_hoeff(d, beta, eps, delta):
    """Hoeffding version with the same (correct) net: (8 e^{2 beta}/eps^2) * entropy."""
    rho = np.sqrt(beta)
    L = np.exp(beta) * (np.sqrt(d) + 2 * rho + np.sqrt(2 * np.log(2 / delta)))
    ent = 2 * d * np.log(1 + 8 * rho * L / eps) + np.log(4 / delta)
    return 8 * np.exp(2 * beta) / eps ** 2 * ent


ex = []
for (R, d) in [(1.0, 16), (1.0, 64), (1.0, 256), (1.0, 1024), (2.0, 64), (4.0, 64)]:
    beta = R * R / np.sqrt(d)
    for eps in (0.05,):
        ex.append(dict(R=R, d=d, beta=beta, eps=eps, m_new=m_new(d, beta, eps, 0.05),
                       m_hoeff=m_hoeff(d, beta, eps, 0.05)))
        print(ex[-1])
out["uniform_examples"] = ex

"""### Centring identity and stability bound (Lemma 7.1, Theorem 7.2)"""

#  attention: sharp stability bound sanity check + constants
worst = 0.0
for trial in range(20000):
    N_ = rng.integers(2, 30)
    beta_ = rng.uniform(0.1, 3)
    dv = 3
    K = np.exp(rng.uniform(-beta_, beta_, size=N_))
    V = rng.normal(size=(N_, dv))
    V /= np.maximum(1, np.linalg.norm(V, axis=1, keepdims=True))
    epsK = rng.uniform(0, 0.9) * np.exp(-beta_)
    Kh = K + rng.uniform(-epsK, epsK, size=N_)
    A = (K[:, None] * V).sum(0) / K.sum()
    Ah = (Kh[:, None] * V).sum(0) / Kh.sum()
    rV = np.linalg.norm(V - A, axis=1).mean()
    bound = epsK * rV / (K.mean() - epsK)
    lhs = np.linalg.norm(Ah - A)
    # centring identity
    ident = ((Kh - K)[:, None] * (V - A)).sum(0) / Kh.sum()
    assert np.allclose(ident, Ah - A, atol=1e-10)
    assert lhs <= bound + 1e-12
    worst = max(worst, lhs / bound if bound > 0 else 0)
print("stability bound: max lhs/bound over random trials =", worst)
out["stab_worst_ratio"] = worst

with open("numerics.json", "w") as fh:
    json.dump(out, fh, indent=1)
print("\nAll assertions passed. Results written to numerics.json and attn_rows.npy.")