r"""
weilform -- the Weil explicit formula and its quadratic form, in a form that
survives its own cross-check.

CONVENTION (this is the one everything else here depends on).  For a test
function g on R with Fourier transform h(r) = \int g(x) e^{irx} dx,

    sum_rho h(gamma_rho)
        =  h(i/2) + h(-i/2)                                  [pole terms]
         - sum_{n>=2} (Lambda(n)/sqrt(n)) [g(log n) + g(-log n)]   [primes]
         + (1/2pi) \int_R h(r) D(r) dr                       [archimedean]

with the archimedean density

    D(r) = Re psi(1/4 + i r/2) - log(pi)

and the sum on the left running over ALL non-trivial zeros, i.e. over both
+gamma and -gamma.  D(r) is asymptotically log(r/2pi), which is the smooth
zero-counting density -- that is the cheapest sanity check on the convention
and it is worth re-running whenever you touch this file.

WEIL'S CRITERION.  RH holds iff W(f * f~) >= 0 for all test functions f, where
W is the functional above.  Writing g = f * f~ makes h(r) = |F(r)|^2 >= 0 on
the real line, so under RH every term of sum_rho h(gamma) is non-negative.

THE ONE THING THAT WILL BITE YOU.  W(f * f~) is a near-total cancellation of
terms that are individually O(1)-O(100).  In a typical evaluation the pole
term is +1.52, the archimedean term is -1.45, the prime sum is +0.07, and the
answer is +1.9e-4.  For the quadratic form the cancellation runs to ~19 orders
of magnitude.  Consequences:

  * The prime sum must be carried until its terms are below the TARGET
    accuracy, not below some fixed relative tolerance.  Truncating the tail
    at 1e-5 -- which looks generous -- silently swamps an answer of size
    1e-8.  This produced a false counterexample to RH during development
    (lambda_min = -208 at support width 12) that passed a condition-number
    diagnostic and was caught only by validate.py.
  * Double precision is not enough past narrow support.  Use mpmath.
  * More precision does NOT fix a truncation error.  If raising dps leaves
    the answer unchanged to every reported digit, the limiting error is
    systematic, not arithmetic.  Look at your cutoffs.

ALWAYS run validate.py after changing anything in this file.
"""

import math

from mpmath import (mp, mpf, mpc, matrix, quad, exp, cos, sqrt, pi, log,
                    digamma, cholesky, lu_solve)

__all__ = [
    "archimedean_density", "prime_powers", "prime_cutoff",
    "weil_matrix", "weil_matrix_from_zeros", "gram_matrix", "ldl",
]


# ----------------------------------------------------------------- archimedean

def archimedean_density(r):
    """D(r) = Re psi(1/4 + i r/2) - log(pi).

    Asymptotically log(r / 2pi), i.e. the smooth zero-counting density.
    Negative for |r| < 6.289836 (compare 2pi = 6.283185); that sign defect is
    real, and is compensated by the pole terms, not by anything local.
    """
    return (digamma(mpf(1) / 4 + mpc(0, 1) * r / 2)).real - log(pi)


# --------------------------------------------------------------------- primes

def prime_powers(nmax):
    """[(n, log p) for every prime power n = p^k <= nmax]."""
    sieve = bytearray([1]) * (nmax + 1)
    sieve[0] = sieve[1] = 0
    for p in range(2, int(nmax ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = bytearray(len(sieve[p * p::p]))
    out = []
    for p in range(2, nmax + 1):
        if sieve[p]:
            pk = p
            while pk <= nmax:
                out.append((pk, math.log(p)))
                pk *= p
    return out


def prime_cutoff(sigma, target=1e-30):
    """How far past |log n| = Lambda the prime sum must be carried.

    With Gaussian test functions of width sigma the prime terms carry a factor
    exp(-(d - log n)^2 / (4 sigma^2)).  Returns the smallest c with
    exp(-c^2 / (4 sigma^2)) < target.  Read the module docstring before
    lowering `target`: this is exactly the knob that manufactured a false
    refutation of RH.
    """
    return float(2 * sigma * math.sqrt(-math.log(target)))


# ---------------------------------------------------------------- the form

def _basis(lam, sigma, ratio):
    """Gaussian nodes on [0, lam], spaced `ratio` * sigma apart."""
    spacing = ratio * sigma
    n = int(round(lam / spacing)) + 1
    return [mpf(spacing) * i for i in range(n)], n


def gram_matrix(lam, sigma, ratio=2.0):
    """L^2 Gram matrix of the Gaussian basis.

    Keeping `ratio` = spacing/sigma fixed holds the conditioning fixed as the
    basis grows, which is what lets you vary lam without confounding.
    """
    u, n = _basis(lam, sigma, ratio)
    s = mpf(sigma)
    G = matrix(n, n)
    for i in range(n):
        for j in range(i, n):
            d = u[i] - u[j]
            G[i, j] = G[j, i] = s * sqrt(pi) * exp(-d * d / (4 * s * s))
    return G


def weil_matrix(lam, sigma, ratio=2.0, dps=40, quad_pts=200, target=1e-30):
    """The Weil quadratic form, assembled from the ARITHMETIC side.

    Returns (M, G, u).  For real coefficient vectors c,

        c^T M c  =  W(f * f~)        with f = sum_k c_k phi_k
        c^T G c  =  ||f||_{L^2}^2

    M is built from poles, primes and the archimedean integral -- it never
    looks at the zeros.  That is what makes validate.py a genuine check rather
    than a tautology, and it is also why M can come out numerically negative
    when a cutoff is wrong.
    """
    mp.dps = dps
    s = mpf(sigma)
    s2 = s * s
    u, n = _basis(lam, sigma, ratio)

    rt = sqrt(2 * pi) * s
    a = [rt * exp(-x / 2 + s2 / 8) for x in u]
    b = [rt * exp(x / 2 + s2 / 8) for x in u]

    cut = prime_cutoff(sigma, target)
    pp = prime_powers(int(math.exp(float(lam) + cut)) + 10)

    # archimedean integration range: exp(-s^2 R^2) below target
    R = mpf(math.sqrt(-math.log(target)) / float(sigma))

    arch_cache, prime_cache = {}, {}

    def arch(d):
        key = mp.nstr(d, 20)
        if key not in arch_cache:
            pts = [-R + 2 * R * j / quad_pts for j in range(quad_pts + 1)]
            arch_cache[key] = s2 * quad(
                lambda r: cos(r * d) * exp(-s2 * r * r) * archimedean_density(r),
                pts)
        return arch_cache[key]

    def primes(d):
        key = mp.nstr(d, 20)
        if key not in prime_cache:
            dd = abs(float(d))
            tot = mpf(0)
            for nn, lp in pp:
                x = math.log(nn)
                if abs(x - dd) > cut and abs(x + dd) > cut:
                    continue
                X = log(mpf(nn))
                w = mpf(lp) / sqrt(mpf(nn)) * s * sqrt(pi)
                tot += w * (exp(-(d - X) ** 2 / (4 * s2))
                            + exp(-(d + X) ** 2 / (4 * s2)))
            prime_cache[key] = tot
        return prime_cache[key]

    M = matrix(n, n)
    G = matrix(n, n)
    for i in range(n):
        for j in range(i, n):
            d = u[i] - u[j]
            M[i, j] = M[j, i] = a[i] * b[j] + a[j] * b[i] - primes(d) + arch(d)
            G[i, j] = G[j, i] = s * sqrt(pi) * exp(-d * d / (4 * s2))
    return M, G, u


def weil_matrix_from_zeros(gammas, lam, sigma, ratio=2.0, dps=40):
    """The same form, assembled from the ZERO side: M = sum_g w_g Re[v_g v_g*].

    Use this for validation, and for swapping the zeros out (see
    experiments/).  Note the structural fact: for ANY real sequence {gamma}
    this M is a non-negative combination of rank-one positive matrices, hence
    positive semi-definite automatically.  Nothing computed on this side can
    bear on RH -- reality of the zeros is what makes it PSD in the first
    place.  lambda_min here measures rank and resolution, nothing more.
    """
    mp.dps = dps
    s = mpf(sigma)
    s2 = s * s
    u, n = _basis(lam, sigma, ratio)

    M = matrix(n, n)
    for g in gammas:
        g = mpf(g)
        w = exp(-s2 * g * g)
        if w < mpf(10) ** (-dps - 10):
            continue
        c = 2 * (2 * pi * s2) * w
        for i in range(n):
            for j in range(i, n):
                M[i, j] = M[j, i] = M[i, j] + c * cos(g * (u[i] - u[j]))
    return M, gram_matrix(lam, sigma, ratio), u


# ------------------------------------------------------------- certificates

def ldl(M):
    """LDL^T without pivoting.  Returns (L, d, ok).

    ok is True iff every pivot is positive, in which case
        c^T M c = sum_i d_i (sum_j L_ij c_j)^2
    is a sum-of-squares certificate for positivity of the form on this basis.

    A certificate is only meaningful if min(d) clears the accumulated error;
    compare against the residual reported by validate.py.
    """
    n = M.rows
    L = matrix(n, n)
    d = [mpf(0)] * n
    for j in range(n):
        s = M[j, j] - sum(L[j, k] ** 2 * d[k] for k in range(j))
        d[j] = s
        L[j, j] = mpf(1)
        if s <= 0:
            return L, d, False
        for i in range(j + 1, n):
            L[i, j] = (M[i, j]
                       - sum(L[i, k] * L[j, k] * d[k] for k in range(j))) / s
    return L, d, True


def generalized_min_eig(M, G):
    """Smallest eigenvalue of M relative to G (i.e. of G^{-1/2} M G^{-1/2}).

    This is min over f in span(basis) of W(f*f~)/||f||^2.  Because the spans
    are nested as the basis grows, this quantity is monotonically
    non-increasing by construction -- its decay is a theorem about nested
    minima and is NOT evidence about RH.  See experiments/.
    """
    from mpmath import eigsy
    n = M.rows
    Lc = cholesky(G)
    Y = matrix(n, n)
    for j in range(n):
        Y[:, j] = lu_solve(Lc, M[:, j])
    Z = matrix(n, n)
    for i in range(n):
        Z[i, :] = lu_solve(Lc, Y[i, :].T).T
    for i in range(n):
        for j in range(i + 1, n):
            v = (Z[i, j] + Z[j, i]) / 2
            Z[i, j] = Z[j, i] = v
    ev, _ = eigsy(Z)
    return min(ev)
