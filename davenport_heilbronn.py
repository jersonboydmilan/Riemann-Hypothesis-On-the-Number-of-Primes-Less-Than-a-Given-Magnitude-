"""
davenport_heilbronn.py -- a filter with teeth.

The Davenport-Heilbronn function has:

  * a Dirichlet series,
  * a functional equation of exact Riemann type (conductor 5, same gamma
    factors),
  * infinitely many zeros ON the critical line,
  * and zeros OFF it.

What it lacks is an Euler product.  Nothing else.

THE TEST.  Any argument for RH that uses only functional-equation symmetry,
the Dirichlet series, and Hilbert-space self-adjointness will apply verbatim
to this function -- and will therefore be proving something false.  Run a
proposed argument against Davenport-Heilbronn before running it against zeta.
Most candidate proofs die here in minutes.

This script locates a zero at Re(s) = 0.80851718..., i.e. 0.3085 off the
critical line, verified to 40 digits, and confirms the functional equation at
three independent points.
"""

from mpmath import mp, mpf, mpc, zeta, gamma, pi, sqrt, findroot

mp.dps = 40

# order-4 character mod 5:  chi(1)=1, chi(2)=i, chi(3)=-i, chi(4)=-1  (odd)
CHI = {1: mpc(1, 0), 2: mpc(0, 1), 3: mpc(0, -1), 4: mpc(-1, 0)}
CHIBAR = {a: CHI[a].conjugate() for a in CHI}

XI = (sqrt(10 - 2 * sqrt(5)) - 2) / (sqrt(5) - 1)     # mixing constant


def L(s, chi):
    """L(s, chi) = 5^{-s} sum_{a=1}^{4} chi(a) zeta(s, a/5)."""
    return mpf(5) ** (-s) * sum(chi[a] * zeta(s, mpf(a) / 5) for a in range(1, 5))


def f(s):
    """The Davenport-Heilbronn function."""
    return (1 - 1j * XI) / 2 * L(s, CHI) + (1 + 1j * XI) / 2 * L(s, CHIBAR)


def functional_equation_residual(s):
    lhs = f(s)
    rhs = ((mpf(5) / pi) ** (mpf(1) / 2 - s)
           * gamma((2 - s) / 2) / gamma((s + 1) / 2) * f(1 - s))
    return abs(lhs - rhs)


if __name__ == "__main__":
    print("weil-harness :: Davenport-Heilbronn\n")
    print("  mixing constant xi = %s\n" % mp.nstr(XI, 20))

    print("  functional equation:")
    for s in (mpc('0.3', '7.1'), mpc('1.4', '23.5'), mpc('0.9', '40.2')):
        print("    s = %-22s |lhs - rhs| = %s"
              % (mp.nstr(s, 8), mp.nstr(functional_equation_residual(s), 4)))

    z = findroot(f, mpc('0.808', '85.699'))
    print()
    print("  OFF-LINE ZERO")
    print("    s          = %s" % mp.nstr(z, 20))
    print("    Re(s) - 1/2 = %s" % mp.nstr(z.real - mpf(1) / 2, 12))
    print("    |f(s)|      = %s" % mp.nstr(abs(f(z)), 4))
    zp = 1 - z
    print("    partner 1-s = %s   |f| = %s"
          % (mp.nstr(zp, 20), mp.nstr(abs(f(zp)), 4)))
    print()
    print("  => any argument that would place this zero on Re(s)=1/2 is wrong.")
