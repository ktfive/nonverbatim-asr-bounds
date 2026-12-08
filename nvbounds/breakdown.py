"""Breakdown analysis: relax the common-fabrication-fraction assumption (A3).

Under the taxonomy assumption (A2), each system s has an unknown fraction lambda_s in [0, 1] of its
content insertions that are fabricated, and theta_s = U_s - lambda_s (U_s - C_s).
Assumption A3(delta) states |lambda_A - lambda_B| <= delta. delta = 0 is A3 (procedure P3),
delta = 1 imposes no cross-system restriction (procedure P2).

The difference theta_A - theta_B is affine in (lambda_A, lambda_B), so over the polygon
{(lambda_A, lambda_B) in [0, 1]^2 : |lambda_A - lambda_B| <= delta} its extremes are attained at the
vertices (0,0), (1,1), (delta,0), (0,delta), (1,1-delta), (1-delta,1).
A sign is identified at level alpha if the one-sided bootstrap bound of every vertex statistic has
that sign (an intersection-union test). The breakdown point delta* of a ranking is the largest delta
at which its sign remains identified.
"""
import numpy as np

GRID = np.round(np.arange(0.0, 1.0 + 1e-9, 0.01), 2)


def vertices(d):
    return [(0.0, 0.0), (1.0, 1.0), (d, 0.0), (0.0, d), (1.0, 1.0 - d), (1.0 - d, 1.0)]


def region_at(Ca, Ua, Cb, Ub, d, alpha=0.025):
    """One-sided bootstrap bounds (lo, hi) of the identification region under A2 and A3(d)."""
    lo, hi = np.inf, -np.inf
    for la, lb in vertices(d):
        x = (Ua - la * (Ua - Ca)) - (Ub - lb * (Ub - Cb))
        lo = min(lo, float(np.quantile(x, alpha)))
        hi = max(hi, float(np.quantile(x, 1 - alpha)))
    return lo, hi


def sign_at(Ca, Ua, Cb, Ub, d, alpha=0.025, kappa=0.0):
    """Sign of theta_A - theta_B identified under A2 and A3(d), allowing a rewrite differential |kappa|."""
    lo, hi = region_at(Ca, Ua, Cb, Ub, d, alpha)
    return 1 if lo > kappa else (-1 if hi < -kappa else 0)


def kappa_star(lo, hi):
    """Largest rewrite differential |kappa| at which the sign of a region [lo, hi] stays identified."""
    m = max(lo, -hi)
    return m if m > 0 else None


def breakdown(Ca, Ua, Cb, Ub, grid=GRID, extra=()):
    """Return (delta_star, {delta: sign}) where delta_star is None if the sign is not identified at delta = 0."""
    ds = sorted(set(float(x) for x in grid) | set(float(x) for x in extra))
    signs = {d: sign_at(Ca, Ua, Cb, Ub, d) for d in ds}
    s0 = signs[ds[0]]
    if s0 == 0:
        return None, signs
    star = 0.0
    for d in ds:
        if signs[d] == s0:
            star = d
        else:
            break
    return star, signs
