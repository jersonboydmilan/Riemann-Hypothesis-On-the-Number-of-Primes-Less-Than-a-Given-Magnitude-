# weil-harness

**Jerson Boyd Milan**

A validated high-precision implementation of the Weil explicit formula and its
quadratic form, plus the diagnostic apparatus that keeps it honest.

**This repository contains no claim about the Riemann Hypothesis.** It contains
a correct implementation, an independent cross-check, and a written record of
four numerical findings that looked real, survived their first diagnostic, and
turned out to be artifacts.

---

## Why this exists

Weil's criterion states that RH holds if and only if `W(f * f~) >= 0` for all
test functions `f`, where `W` is the explicit-formula functional on the adele
class space. That makes `W` an attractive thing to compute.

It is also a trap, for one specific reason: **`W` is a near-total cancellation
of terms that are individually large.** A representative evaluation:

```
pole terms         +1.520992237081
prime sum          +0.069510605750    (subtracted)
archimedean        -1.451294263905
                   ----------------
total              +0.000187367426
```

Four digits of cancellation in the scalar case; roughly nineteen orders of
magnitude in the quadratic form. Every habit that serves you elsewhere —
truncating a tail at `1e-5`, trusting a condition number, believing double
precision — fails here, and fails *quietly*, producing plausible numbers.

## What is validated, and how

`validate.py` runs two independent checks. Both compare the arithmetic side
(poles − primes + archimedean) against a direct sum over true zeta zeros. The
two sides share no inputs.

```
[1] SCALAR EXPLICIT FORMULA          |LHS - RHS|         2.145e-18
[2] QUADRATIC FORM                   relative residual   1.744e-15
```

Run it after touching anything. A residual that does **not** improve when you
raise `dps` is a truncation error, not a rounding error — go look at your
cutoffs.

## Contents

| file | what it does |
|---|---|
| `weilform.py` | core: archimedean density, prime sums, the form `M` and Gram `G`, LDL certificates |
| `validate.py` | the cross-check against true zeta zeros |
| `certificates.py` | sum-of-squares certificates for Weil positivity on a finite basis |
| `davenport_heilbronn.py` | locates an off-line zero; a filter for proposed arguments |
| `robin_ca.py` | Robin's inequality over colossally abundant numbers |
| `experiments/what_lambda_min_measures.py` | shows the eigenvalue decay is an envelope artifact |
| `experiments/poisson_control.py` | kills a spurious rigidity finding with a control |

```bash
pip install -r requirements.txt
python validate.py
```

`validate.py` exits non-zero when either check fails, and CI runs it on every push and pull
request (about 80 seconds).

## Results reproduced

**Davenport–Heilbronn** — a function with a Dirichlet series, a functional
equation of exact Riemann type, and infinitely many zeros on the critical line,
but no Euler product. It has a zero at

```
s = 0.80851718245663738555 + 85.699348485377592172 i     (0.3085 off the line)
```

verified to 40 digits, functional equation confirmed at three points. **Use it
as a filter:** any argument for RH that relies only on functional-equation
symmetry and Hilbert-space self-adjointness applies verbatim here, and is
therefore proving something false.

**Robin's criterion** — verified over 36,791 colossally abundant numbers up to
`n ~ 10^175000`. Supremum of `sigma(n) / (e^gamma n log log n)` is
`0.99984883874`, attained at the *top* of the range. Margin `1.5e-4` and
shrinking. (Briggs 2006 went vastly further; the point here is the margin, not
the range.)

**Sum-of-squares certificates** — Weil positivity certified on a Gaussian basis
at support widths 1, 2, 3, with every pivot clearing the error floor by eight
to ten orders. This proves positivity *on the span of that basis* and nothing
more; the set of test functions of bounded support is infinite-dimensional, so
the gap is already infinite-dimensional before any limit is taken.

## Four things that were wrong

These are the reason the repository exists. Each was asserted with confidence,
each passed its first check, each died to something external.

**1. A false counterexample to RH.** At support width 12, double precision
returned `lambda_min = -208`. Conditioning was fine (`cond(G) ~ 17`), so the
standard diagnostic cleared it. Cause: the prime sum was truncated at a
tolerance that was generous relative to the *terms* and enormous relative to
the *answer*. Caught only by `validate.py`.

**2. A "(log X)^2 precision scaling law."** A second difference computed from
three data points with one degree of freedom. Not a law. Not publishable.

**3. Basis ill-conditioning as the cause of eigenvalue decay.** Testable, and
false: with `spacing/sigma` held fixed, `cond(G)` stayed between 4.3 and 5.8
while `lambda_min` fell twelve orders.

**4. The decay as a signature of the de Bruijn–Newman constant.** The most
seductive of the four, because `Lambda_dBN = 0` really does mean RH holds with
zero margin, and a decaying positivity margin *looks* like that. It was the
Gaussian envelope `exp(-sigma^2 gamma^2)` running out of effective zeros. At
**constant** support width, varying `sigma` alone moves `lambda_min` across
fifteen orders, tracking the effective zero count exactly. Run
`experiments/what_lambda_min_measures.py`.

A fifth, caught by control rather than by argument: Poisson-versus-GUE
"spectral rigidity" was an artifact of where a single random sequence started.
Anchored at `gamma_1` and averaged over 300 draws, random spacing performs as
well as rigid spacing, and the spread spans eleven orders. See
`experiments/poisson_control.py`.

## A structural fact worth internalizing

Assembled from the zero side, `M = sum_g w_g Re[v_g v_g*]` is a non-negative
combination of rank-one positive matrices — hence positive semi-definite for
**any** real sequence `{gamma}`, whatever its spacing statistics or arithmetic
content. Reality of the zeros is what makes it PSD in the first place.

So no computation on that side can bear on RH. `lambda_min` there measures rank
and resolution, nothing else. Several plausible-sounding experimental programs
die on this observation alone.

Relatedly: `lambda_min` over a growing basis is a minimum over nested spans, so
its decay is a theorem about nested minima, not a measurement of anything
arithmetic.

## What the frontier actually looks like

Not addressed by any code here, but worth stating so nobody mistakes this
repository for progress.

Connes and Consani proved Weil positivity **at the single archimedean place,
at cutoff parameter 1**, by compressing the scaling action onto the Sonin space
(*Selecta Math.* 27:77, 2021). Two independent extensions remain open:

- cutoff → ∞ at one place, needing an operator-valued Szegő-type bound with
  error below the Slepian plunge;
- one place → all places, the semi-local case, where positivity implies RH.

Neither is nested inside the other, and nothing computational touches either.

## References

- A. Weil, *Sur les "formules explicites" de la théorie des nombres premiers* (1952)
- E. Bombieri, *Problems of the Millennium: the Riemann Hypothesis*, Clay Mathematics Institute
- A. Connes, *Trace formula in noncommutative geometry and the zeros of the Riemann zeta function*, Selecta Math. 5 (1999) 29–106
- A. Connes, C. Consani, *Weil positivity and trace formula, the archimedean place*, Selecta Math. 27:77 (2021)
- B. Rodgers, T. Tao, *The de Bruijn–Newman constant is non-negative* (2018)
- G. Robin, *Grandes valeurs de la fonction somme des diviseurs et hypothèse de Riemann* (1984)
- D. Slepian, H. Pollak, *Prolate spheroidal wave functions, Fourier analysis and uncertainty*, Bell Syst. Tech. J. 43 (1964)
- H. Davenport, H. Heilbronn, *On the zeros of certain Dirichlet series* (1936)

## Author

Jerson Boyd Milan — [jersonboydmilan.com](https://jersonboydmilan.com)

Developed in an AI-assisted session. The four artifacts documented above were
produced during that work and caught by the controls included here; that
history is the reason the repository exists in this form.

## License

MIT.
