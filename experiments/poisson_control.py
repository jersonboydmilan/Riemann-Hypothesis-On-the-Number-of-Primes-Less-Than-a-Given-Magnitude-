"""
poisson_control.py -- how a single realization manufactured a finding.

THE CLAIM (wrong).  Replacing the zeta zeros by a Poisson sequence of the same
mean density made lambda_min collapse, while the rigid (GUE-like) real zeros
did not.  This was read as spectral rigidity preserving matrix rank, and was
about to motivate a whole experimental program.

THE BUG.  The Poisson sequence was started at T = 10, so its first point
typically landed near 23, while gamma_1 = 14.13.  Since the weight is
exp(-sigma^2 gamma^2), that difference alone moves the leading term by two
orders of magnitude.  The comparison measured starting position, not spacing
statistics.  And it was a single draw.

THE CONTROL.  Run 300 realizations; report the distribution.  Then repeat with
the sequence shifted so its first point sits exactly at gamma_1.

RESULT.  Anchored Poisson matches the real zeros closely, and the spread
across realizations spans ~11 orders of magnitude -- so one draw carried no
information at all.  There is no rigidity effect here.

GENERAL LESSON.  When a control is cheap, run it before believing the effect,
not after publishing it.
"""

import math
import sys
import os

import numpy as np
from scipy.linalg import eigh
from mpmath import mp, zetazero

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

mp.dps = 25
SIGMA, RATIO, DRAWS = 0.12, 2.0, 300


def lam_min(gammas, lam, sigma=SIGMA, ratio=RATIO):
    sp = ratio * sigma
    n = int(round(lam / sp)) + 1
    u = np.arange(n) * sp
    D = u[:, None] - u[None, :]
    w = np.exp(-sigma ** 2 * gammas ** 2)
    M = np.zeros((n, n))
    for g, wt in zip(gammas, w):
        if wt < 1e-300:
            continue
        M += 2 * (2 * np.pi * sigma ** 2) * wt * np.cos(g * D)
    G = sigma * math.sqrt(math.pi) * np.exp(-D ** 2 / (4 * sigma ** 2))
    return eigh(M, G, eigvals_only=True).min()


def poisson(rng, start, n=80):
    """Points with the Riemann-von Mangoldt mean density, Poisson spacings."""
    out, T = [], start
    while len(out) < n:
        dens = math.log(max(T, 7) / (2 * math.pi)) / (2 * math.pi)
        T += rng.exponential(1.0 / max(dens, 1e-6))
        out.append(T)
    return np.array(out)


def main():
    real = np.array([float(zetazero(k).imag) for k in range(1, 81)])
    print("weil-harness :: Poisson control\n")
    print("  gamma_1 = %.4f,  weight exp(-s^2 g^2) = %.3e\n"
          % (real[0], math.exp(-SIGMA ** 2 * real[0] ** 2)))

    for lam in (2, 3):
        base = lam_min(real, lam)
        raw, anc = [], []
        for s in range(DRAWS):
            raw.append(lam_min(poisson(np.random.default_rng(s), 10.0), lam))
            p = poisson(np.random.default_rng(10_000 + s), 10.0)
            anc.append(lam_min(p - p[0] + real[0], lam))
        raw, anc = np.array(raw), np.array(anc)

        print("  Lambda = %d" % lam)
        print("    REAL zeta zeros                %+.3e" % base)
        print("    Poisson, start=10   median     %+.3e   [5%%..95%%: %.1e, %.1e]"
              % (np.median(raw), np.percentile(raw, 5), np.percentile(raw, 95)))
        print("    Poisson, ANCHORED   median     %+.3e   [5%%..95%%: %.1e, %.1e]"
              % (np.median(anc), np.percentile(anc, 5), np.percentile(anc, 95)))
        print()

    print("  -> once the starting point is controlled, random spacing performs")
    print("     as well as rigid spacing.  The 'rigidity effect' was an artifact.")


if __name__ == "__main__":
    main()
