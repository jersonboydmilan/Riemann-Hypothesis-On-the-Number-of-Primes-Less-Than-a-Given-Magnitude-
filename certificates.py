"""
certificates.py -- sum-of-squares certificates for Weil positivity on a finite
basis.

WHAT A CERTIFICATE HERE PROVES.  Every pivot d_i positive gives

    c^T M c = sum_i d_i (sum_j L_ij c_j)^2  >=  0

for all real c -- i.e. Weil positivity on the span of this particular basis,
out to this particular support width.  That is a real, checkable statement and
a very small one.

WHAT IT DOES NOT PROVE.  Anything about RH.  The set of test functions of
support <= Lambda is infinite-dimensional; a basis of 13 Gaussians is a
13-dimensional slice of it.  The gap is already infinite-dimensional at fixed
Lambda, before any limit is taken.  Weil positivity for restricted support has
been known qualitatively since Bombieri.

CHOOSING sigma.  The form's magnitude scales like exp(-sigma^2 gamma_1^2).  At
sigma = 0.3 the answer is ~1e-17 against inputs of ~1e2 and no amount of
precision resolves it; at sigma = 0.12 it is ~1e-2 and certificates verify
comfortably.  This is a property of the test-function envelope, not of the
Weil form.
"""

import time

from mpmath import mp, mpf

import weilform as wf
from validate import form_check


def certify(lam, sigma=0.12, dps=40, show_pivots=False):
    t0 = time.time()
    M, G, u = wf.weil_matrix(lam, sigma, dps=dps)
    L, d, ok = wf.ldl(M)
    dt = time.time() - t0
    return M, G, d, ok, dt


if __name__ == "__main__":
    SIGMA, DPS = 0.12, 40
    print("weil-harness :: sum-of-squares certificates")
    print("sigma = %s, mp.dps = %d\n" % (SIGMA, DPS))
    print("   Lam   N    min pivot            max pivot          cert")
    print("   " + "-" * 62)

    for lam in (1.0, 2.0, 3.0):
        M, G, d, ok, dt = certify(lam, SIGMA, DPS)
        print("   %4.1f %3d    %-19s  %-17s  %s  (%.0fs)"
              % (lam, M.rows, mp.nstr(min(d), 10), mp.nstr(max(d), 8),
                 "PASS" if ok else "FAIL", dt))
        if ok and lam == 2.0:
            print()
            print("   certificate at Lambda = 2:")
            print("     c^T M c = sum_i d_i (sum_j L_ij c_j)^2")
            for i, di in enumerate(d):
                print("       d_%-2d = %s" % (i, mp.nstr(di, 14)))
            print()

    print("   (compare min pivot against the residual from validate.py;")
    print("    a pivot below that residual certifies nothing)")
