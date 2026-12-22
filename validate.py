"""
validate.py -- the only thing in this repo that makes the rest trustworthy.

Two independent checks:

  1. SCALAR.  Evaluate the explicit formula for a Gaussian test function from
     the arithmetic side (poles - primes + archimedean) and compare against a
     direct sum over true zeta zeros.

  2. QUADRATIC FORM.  Build M from the arithmetic side, contract with a fixed
     coefficient vector, and compare against 2 * sum_g |F(gamma)|^2.

Neither check knows anything about the other's inputs, so agreement is
meaningful.  During development check 2 was the only thing that caught a
false counterexample to RH (lambda_min = -208) produced by a prime-sum
truncation that a condition-number diagnostic had cleared.

Run this after touching weilform.py.  A residual that does not improve when
you raise `dps` is a truncation error, not a rounding error.  Exits non-zero
on FAIL, so CI (.github/workflows/validate.yml) runs it on every push.
"""

import math
import sys

from mpmath import mp, mpf, mpc, exp, sqrt, pi, log, quad, zetazero

import weilform as wf

DPS = 30
N_ZEROS = 40


def scalar_check(a=0.3, verbose=True):
    """Explicit formula for g(x) = exp(-x^2 / 2a^2), h(r) = a sqrt(2pi) e^{-a^2 r^2/2}."""
    mp.dps = DPS
    a = mpf(a)

    def g(x):
        return exp(-x * x / (2 * a * a))

    def h(r):
        return a * sqrt(2 * pi) * exp(-a * a * r * r / 2)

    pole = 2 * a * sqrt(2 * pi) * exp(a * a / 8)          # h(i/2) + h(-i/2)

    cut = wf.prime_cutoff(float(a), 1e-35)
    prime = mpf(0)
    for n, lp in wf.prime_powers(int(math.exp(cut)) + 10):
        prime += mpf(lp) / sqrt(mpf(n)) * 2 * g(log(mpf(n)))

    R = mpf(40) / a
    pts = [-R + 2 * R * j / 400 for j in range(401)]
    arch = quad(lambda r: h(r) * wf.archimedean_density(r), pts) / (2 * pi)

    rhs = pole - prime + arch
    lhs = 2 * sum(h(zetazero(n).imag) for n in range(1, N_ZEROS + 1))

    if verbose:
        print("  [1] SCALAR EXPLICIT FORMULA   (gaussian, a = %s)" % mp.nstr(a, 3))
        print("      pole terms        %s" % mp.nstr(pole, 15))
        print("      prime sum         %s   (subtracted)" % mp.nstr(prime, 15))
        print("      archimedean       %s" % mp.nstr(arch, 15))
        print("      -> RHS            %s" % mp.nstr(rhs, 15))
        print("      zeros  sum h(g)   %s   (%d zeros)" % (mp.nstr(lhs, 15), N_ZEROS))
        print("      |LHS - RHS|       %s" % mp.nstr(abs(lhs - rhs), 4))
    return abs(lhs - rhs)


def form_check(lam=2.0, sigma=0.12, dps=DPS, verbose=True):
    """Quadratic form: arithmetic side vs. zero side, on a fixed vector."""
    mp.dps = dps
    M, G, u = wf.weil_matrix(lam, sigma, dps=dps)
    n = M.rows
    c = [mpf(1) / (1 + k) - mpf(k) / 13 for k in range(n)]

    via_matrix = sum(c[i] * M[i, j] * c[j] for i in range(n) for j in range(n))

    gammas = [zetazero(k).imag for k in range(1, 81)]
    direct = mpf(0)
    for g in gammas:
        F = sum(c[k] * sqrt(2 * pi) * mpf(sigma) * exp(mpc(0, 1) * g * u[k])
                for k in range(n))
        direct += 2 * abs(F) ** 2 * exp(-mpf(sigma) ** 2 * g * g)

    rel = abs(via_matrix - direct) / abs(direct)
    if verbose:
        print()
        print("  [2] QUADRATIC FORM            (Lambda = %s, sigma = %s, N = %d)"
              % (lam, sigma, n))
        print("      c^T M c   (arithmetic)  %s" % mp.nstr(via_matrix, 15))
        print("      2 sum |F(g)|^2 (zeros)  %s" % mp.nstr(direct, 15))
        print("      relative residual       %s" % mp.nstr(rel, 4))
    return rel


if __name__ == "__main__":
    print("weil-harness :: validation\n")
    s = scalar_check()
    f = form_check()
    print()
    ok = (s < mpf(10) ** -12) and (f < mpf(10) ** -9)
    print("  VERDICT: %s" % ("PASS" if ok else "FAIL -- check your cutoffs"))
    sys.exit(0 if ok else 1)
