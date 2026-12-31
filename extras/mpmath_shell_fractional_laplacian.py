#!/usr/bin/env python3
"""Independent mpmath check of the three regional formulas for outer radius 1.

Use a positive integer dimension d, s > 0, 0 < a < 1, p,q >= 0 and r >= 0
away from the shell boundaries.
On the shell the direct KdF resummation requires r^2 > 1/2. Use the Julia
continuation for smaller on-shell radii. Pass decimals as strings for precision.
"""

import mpmath as mp

mp.mp.dps = 30


def sph(m):
    return 2 * mp.pi ** ((m + 1) / 2) / mp.gamma((m + 1) / 2)


def cds(d, s):
    # The signed reciprocal Gamma continues the normalisation beyond s = 1.
    half_d = mp.mpf(d) / 2
    return -mp.mpf(4) ** s * mp.gamma(half_d + s) * mp.rgamma(-s) / mp.pi ** half_d


def hole_action(d, s, a, r, p, q, kmax=1000):
    d, s, a, r, p, q = map(mp.mpf, (d, s, a, r, p, q))
    lam = (d + 2 * s) / 2
    pref = sph(d - 1) / 2 * (1 - a ** 2) ** (p + q + 1) * a ** (-2 - 2 * s) * mp.beta(p + 1, q + 1)
    xi = r ** 2 / a ** 2
    y = -(1 - a ** 2) / a ** 2
    total, coef = mp.mpf(0), mp.mpf(1)
    tol = mp.mpf(10) ** (-(mp.mp.dps - 2))
    for k in range(kmax):
        term = coef * mp.hyp2f1(p + 1, s + 1 + k, p + q + 2, y)
        total += term
        if k > 3 and abs(term) <= tol * abs(total):
            return -cds(d, s) * pref * total
        coef *= (lam + k) * (s + 1 + k) / ((d / 2 + k) * (k + 1)) * xi
    raise ArithmeticError(f"Hole series did not converge in {kmax} terms")


def exterior_action(d, s, a, r, p, q, kmax=1000):
    d, s, a, r, p, q = map(mp.mpf, (d, s, a, r, p, q))
    lam = (d + 2 * s) / 2
    eta = (d - 2) / 2
    pref = sph(d - 1) / 2 * (1 - a ** 2) ** (p + q + 1) * a ** (d - 2) * \
        mp.beta(p + 1, q + 1) * r ** (-(d + 2 * s))
    z = a ** 2 / r ** 2
    y = -(1 - a ** 2) / a ** 2
    total, coef = mp.mpf(0), mp.mpf(1)
    tol = mp.mpf(10) ** (-(mp.mp.dps - 2))
    for k in range(kmax):
        term = coef * mp.hyp2f1(-eta - k, p + 1, p + q + 2, y)
        total += term
        if k > 3 and abs(term) <= tol * abs(total):
            return -cds(d, s) * pref * total
        coef *= (lam + k) * (s + 1 + k) / ((d / 2 + k) * (k + 1)) * z
    raise ArithmeticError(f"Exterior series did not converge in {kmax} terms")


def kdf(a, nu, A, B, e, cc, y, x):
    a, nu, A, B, e, cc = map(mp.mpf, (a, nu, A, B, e, cc))
    y, x = mp.mpf(y), mp.mpf(x)
    total = mp.mpf(0)
    tol = mp.mpf(10) ** (-(mp.mp.dps - 2))
    for n in range(2000):
        term = (
            mp.rf(a, n) * mp.rf(A, n) * mp.rf(B, n)
            / (mp.rf(e, n) * mp.rf(cc, n) * mp.factorial(n))
            * x ** n
            * mp.hyp2f1(a + n, nu, e + n, y)
        )
        total += term
        if n > 3 and abs(term) <= tol * abs(total):
            return total
    raise ArithmeticError("KdF series did not converge in 2000 terms")


def self_energy(d, s, a, r, p, q):
    d, s, a, r, p, q = map(mp.mpf, (d, s, a, r, p, q))
    if not (a < r < 1 and 2 * r ** 2 > 1):
        raise ValueError("On the shell the direct KdF series requires a < r < 1 and r^2 > 1/2")
    S1 = sph(d - 1)
    Lm = r ** 2 - a ** 2
    Lp = 1 - r ** 2
    lam = (d + 2 * s) / 2
    X = Lm / r ** 2
    Y = -Lm / Lp
    Z = -Lp / r ** 2
    W = -Lp / Lm
    Gr = mp.gamma(d / 2) * mp.gamma(-1 - 2 * s) / (mp.gamma(-s) * mp.gamma((d - 2) / 2 - s))
    Gs = mp.gamma(d / 2) * mp.gamma(1 + 2 * s) / (mp.gamma(lam) * mp.gamma(s + 1))
    f32 = lambda z: mp.hyp3f2(1, s + 2 - d / 2, s + 1, 2, 2 * s + 2, z)

    t1 = S1 / 2 * Gr * r ** (-2 - 2 * s) * Lm ** (p + 1) * Lp ** q * (
        f32(X) - mp.beta(1, p + 1) * kdf(1, -q, s + 2 - d / 2, s + 1, p + 2, 2 * s + 2, Y, X)
    )
    t2 = S1 / 2 * Gs * r ** (2 * s) * Lm ** (p - 2 * s) * Lp ** q * (
        mp.beta(-2 * s, 1) * mp.hyp2f1(-s, 1 - d / 2 - s, 1 - 2 * s, X)
        - mp.beta(-2 * s, p + 1) * kdf(-2 * s, -q, -s, 1 - d / 2 - s, p + 1 - 2 * s, -2 * s, Y, X)
    )
    t3 = S1 / 2 * Gr * r ** (-2 - 2 * s) * Lm ** p * Lp ** (q + 1) * (
        f32(Z) - mp.beta(1, q + 1) * kdf(1, -p, s + 2 - d / 2, s + 1, q + 2, 2 * s + 2, W, Z)
    )
    t4 = S1 / 2 * Gs * r ** (2 * s) * Lm ** p * Lp ** (q - 2 * s) * (
        mp.beta(-2 * s, 1) * mp.hyp2f1(-s, 1 - d / 2 - s, 1 - 2 * s, Z)
        - mp.beta(-2 * s, q + 1) * kdf(-2 * s, -p, -s, 1 - d / 2 - s, q + 1 - 2 * s, -2 * s, W, Z)
    )
    return t1 + t2 + t3 + t4


def inner_tail(d, s, a, r):
    lam = (d + 2 * s) / 2
    return sph(d - 1) * a ** d / d * r ** (-(d + 2 * s)) * mp.hyp2f1(
        lam, s + 1, d / 2 + 1, a ** 2 / r ** 2
    )


def outer_tail(d, s, r):
    lam = (d + 2 * s) / 2
    return sph(d - 1) / (2 * s) * mp.hyp2f1(lam, s, d / 2, r ** 2)


def support_action(d, s, a, r, p, q):
    d, s, a, r, p, q = map(mp.mpf, (d, s, a, r, p, q))

    def action(order):
        energy = self_energy(d, order, a, r, p, q)
        fr = (r ** 2 - a ** 2) ** p * (1 - r ** 2) ** q
        tails = inner_tail(d, order, a, r) + outer_tail(d, order, r)
        return cds(d, order) * (fr * tails + energy)

    # At removable poles take a symmetric limit of the complete expression.
    # Choose h so h^2 is below the working precision and use extra digits
    # for cancellation of the singular terms on either side of the pole.
    if any(x <= 0 and mp.isint(x) for x in (-2 * s, p + 1 - 2 * s, q + 1 - 2 * s)):
        digits = mp.mp.dps
        with mp.extradps(digits + 10):
            h = mp.power(10, -(digits // 2 + 3))
            value = (action(s - h) + action(s + h)) / 2
        return +value
    return action(s)


def fractional_laplacian(d, s, a, r, p, q):
    d, s, a, r, p, q = map(mp.mpf, (d, s, a, r, p, q))
    if not all(map(mp.isfinite, (d, s, a, r, p, q))):
        raise ValueError("expected finite real parameters")
    if not (mp.isint(d) and d >= 1 and s > 0 and 0 < a < 1 and r >= 0 and p >= 0 and q >= 0):
        raise ValueError("expected positive integer d, s > 0, 0 < a < 1 and r,p,q >= 0")
    if r == a or r == 1:
        raise ValueError("r = a or r = 1 is a boundary value, not defined here")
    if mp.isint(s) and (r < a or r > 1):
        return mp.mpf(0)  # The local operator vanishes off support.
    if r < a:
        return hole_action(d, s, a, r, p, q)
    if r > 1:
        return exterior_action(d, s, a, r, p, q)
    return support_action(d, s, a, r, p, q)


if __name__ == "__main__":
    d, s, a, p, q = 2, "0.3", "0.5", "0.3", "0.3"
    print(f"(-Delta)^{s} of (|x|^2-{mp.mpf(a)**2})^{p} (1-|x|^2)^{q} on {a} < |x| < 1:")
    for region, r in (("hole", "0.3"), ("support", "0.8"), ("exterior", "1.5")):
        val = fractional_laplacian(d, s, a, r, p, q)
        print(f"  {region:9s} r={r} :  {mp.nstr(val, 12)}")
