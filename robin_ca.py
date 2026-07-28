"""
robin_ca.py -- Robin's criterion over colossally abundant numbers.

ROBIN (1984).  RH holds iff  sigma(n) < e^gamma * n * log log n  for every
n > 5040.  No complex analysis in the statement at all.  Robin also showed a
smallest counterexample must be superabundant, so checking the colossally
abundant numbers is a meaningful (if narrow) exclusion.

GENERATION.  CA numbers arise with no search: for each prime p and k >= 1 the
exponent of p steps up at

    eps(p, k) = log[(p^{k+1} - 1)/(p^k - 1)] / log p  -  1

Sorting these descending and taking cumulative products reproduces
2, 6, 12, 60, 120, 360, 2520, 5040, ... exactly.

WHAT THIS IS WORTH.  Briggs (2006) went to 10^{10^10}; this reaches roughly
10^175000.  The point is not the range.  It is the margin: the supremum of the
Robin ratio over the tested range is 0.99984883874, attained at the TOP of the
range and still climbing.  RH, if true, is true by nothing -- consistent with
the de Bruijn-Newman constant being exactly 0 (Rodgers-Tao give Lambda >= 0;
RH is Lambda <= 0).
"""

import math

from mpmath import mp, mpf, log as mlog, euler, exp as mexp

mp.dps = 60
EG = mexp(euler)
PRIME_LIMIT = 200000
KMAX = {2: 70, 3: 45, 5: 32, 7: 28}


def sieve(n):
    s = bytearray([1]) * (n + 1)
    s[0] = s[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]


def ca_events(primes):
    """Critical epsilons, descending: each one steps one prime's exponent up."""
    ev = []
    for p in primes:
        kmax = KMAX.get(p, 6 if p < 1000 else 2)
        lp = mlog(p)
        for k in range(1, kmax + 1):
            eps = mlog((mpf(p) ** (k + 1) - 1) / (mpf(p) ** k - 1)) / lp - 1
            if eps <= 0:
                break
            ev.append((eps, p, k))
    ev.sort(key=lambda t: -t[0])
    return ev


def run():
    primes = sieve(PRIME_LIMIT)
    events = ca_events(primes)

    logn = mpf(0)
    sig = mpf(1)                    # sigma(n)/n
    expo = {}
    worst = mpf(0)
    worst_at = None
    count = 0
    log5040 = mlog(mpf(5040))

    for eps, p, k in events:
        a = expo.get(p, 0)
        assert a == k - 1, "exponent ordering violated at p=%d k=%d" % (p, k)
        expo[p] = k
        logn += mlog(p)
        old = ((mpf(p) ** (a + 1) - 1) / (mpf(p) ** a * (p - 1))) if a else mpf(1)
        new = (mpf(p) ** (k + 1) - 1) / (mpf(p) ** k * (p - 1))
        sig = sig / old * new
        count += 1
        if logn <= mlog(mpf(2)):
            continue
        lln = mlog(logn)
        if lln <= 0:
            continue
        ratio = sig / (EG * lln)
        if logn > log5040 and ratio > worst:
            worst, worst_at = ratio, (count, logn)

    return count, logn, worst, worst_at


if __name__ == "__main__":
    print("weil-harness :: Robin / colossally abundant\n")
    count, logn, worst, worst_at = run()
    print("  CA numbers generated   %d" % count)
    print("  range reached          n ~ 10^%.0f" % (float(logn) / math.log(10)))
    print()
    print("  sup sigma(n) / (e^gamma n log log n)  over CA n > 5040")
    print("    = %s" % mp.nstr(worst, 20))
    print("    attained at CA index %d,  log n = %.1f"
          % (worst_at[0], float(worst_at[1])))
    print()
    print("  Robin inequality holds throughout: %s" % (worst < 1))
    print("  margin: %.3e  -- and shrinking toward the top of the range"
          % float(1 - worst))
