module Riesz

using Gamma: gamma
using HypergeometricFunctions: _₂F₁
using QuadGK: quadgk
using SpecialFunctions: beta
import SpecialFunctions

export surface_area_sphere,
    relerr,
    riesz_constant,
    shell_profile,
    hyp2f1,
    radial_kernel_closed,
    radial_kernel_quad,
    radial_kernel_harmonic_closed,
    radial_kernel_harmonic_quad,
    radial_potential_quad,
    radial_potential_profile_quad,
    hole_potential_closed,
    exterior_potential_closed,
    onsupport_potential_closed,
    riesz_potential_closed,
    hole_potential_truncated,
    exterior_potential_truncated,
    polynomial_shell_potential,
    uniform_shell_potential

surface_area_sphere(m::Real) = 2 * pi^((m + 1) / 2) / gamma((m + 1) / 2)
relerr(a, b) = abs(a - b) / max(abs(b), eps(float(real(b))))

riesz_constant(d, sigma) =
    gamma(d / 2 - sigma) / (2^(2sigma) * pi^(d / 2) * gamma(sigma))

function shell_profile(rho, a, b, p, q)
    (a < rho < b) || return zero(float(rho + a + b + p + q))
    return (rho^2 - a^2)^p * (b^2 - rho^2)^q
end

_isnonposint(x::Real) = x <= 0 && isinteger(x)
_isnonposint(x::Complex) = iszero(imag(x)) && _isnonposint(real(x))

function _gauss_series(a, b, c, z; atol=1e-15, rtol=1e-14, maxterms=100_000)
    term = one(float(z))
    total = term
    for n in 0:(maxterms - 1)
        term *= (a + n) * (b + n) / ((c + n) * (n + 1)) * z
        total += term
        abs(term) <= atol + rtol * abs(total) && return total
    end
    error("Gauss series did not converge for z=$z")
end

# exp(logscale) * 2F1(a, b; c; x) for a, b, c >= 0 and 0 <= x < 1, summed in log space
# (all terms positive, so no cancellation and no overflow of the separate factors).
function _scaled_positive_series(a, b, c, x, logscale; rtol=1e-15, maxterms=10_000_000)
    x == 0 && return exp(logscale)
    logt = logscale
    total = exp(logt)
    for n in 0:(maxterms - 1)
        logt += log(a + n) + log(b + n) - log(c + n) - log(n + 1) + log(x)
        term = exp(logt)
        total += term
        n > b * x / (1 - x) + 10 && term <= rtol * total && return total
    end
    error("scaled Gauss series did not converge")
end

function hyp2f1(a, b, c, z; atol=1e-15, rtol=1e-14, maxterms=100_000)
    if z isa Real && z < 0 && !(_isnonposint(a) || _isnonposint(b))
        mapped = z / (z - 1)
        # For large b the library routine can fail (e.g. 2F1(1.3, 101.8; 3.8; 0.75));
        # with nonnegative parameters and 0 <= mapped < 1 the Maclaurin series has
        # positive terms and is evaluated directly.
        if b isa Real && a isa Real && c isa Real && b > 20 && c - a >= 0 && c > 0 && 0 <= mapped < 1
            return _scaled_positive_series(c - a, b, c, mapped, -b * log1p(-z); rtol)
        end
        value = _₂F₁(c - a, b, c, mapped)
        isfinite(value) ||
            (value = _gauss_series(c - a, b, c, mapped; atol, rtol, maxterms))
        return (1 - z)^(-b) * value
    end
    return _₂F₁(a, b, c, z)
end

# Double series; converges slowly when an argument approaches 1, which happens for
# evaluation radii within ~1e-3 of the inner boundary (|y_R| large). Such points are
# outside the parameter ranges used in the paper; use the reference quadrature there.
function _appellf1(a, b1, b2, c, x, y;
                   atol=1e-15, rtol=1e-13, maxterms=10_000)
    total = 0.0
    row = 1.0
    for m in 0:maxterms
        if m > 0
            row *= (a + m - 1) * (b1 + m - 1) / ((c + m - 1) * m) * x
        end
        term = row
        rowsum = term
        for n in 0:(maxterms - m - 1)
            term *= (a + m + n) * (b2 + n) /
                    ((c + m + n) * (n + 1)) * y
            rowsum += term
            abs(term) <= atol + rtol * abs(rowsum) && break
        end
        total += rowsum
        m > 5 && abs(row) <= atol + rtol * abs(total) && return total
    end
    error("Appell F1 did not converge")
end

function _kdf_left(a, nu, A, B, e, C, y, x;
                   atol=1e-15, rtol=1e-12, maxterms=100_000)
    abs(x) < 1 || throw(ArgumentError("left KdF series requires |x|<1"))
    coefficient = 1.0
    total = 0.0
    for n in 0:(maxterms - 1)
        term = coefficient * hyp2f1(a + n, nu, e + n, y)
        total += term
        n > 8 && abs(term) <= atol + rtol * abs(total) && return total
        coefficient *= (a + n) * (A + n) * (B + n) /
                       ((e + n) * (C + n) * (n + 1)) * x
    end
    error("left KdF series did not converge (x = $x is close to 1, i.e. a very small hole; use the ball limit, Corollary riesz:cor:balllimit)")
end

function _kdf_right(a, nu, A, B, e, C, y, x;
                    atol=1e-15, rtol=1e-12, maxterms=100_000)
    x < 0 && y <= 0 || throw(ArgumentError("right KdF continuation requires x<0, y<=0"))
    xp = x / (x - 1)
    yp = y / (y - 1)
    prefactor = (1 - y)^(-nu) * (1 - x)^(-A)
    coefficient = 1.0
    total = 0.0
    for n in 0:(maxterms - 1)
        term = coefficient * _appellf1(e - a, nu, A + n, e + n, yp, xp;
                                        atol, rtol)
        total += term
        n > 8 && abs(term) <= atol + rtol * abs(total) && return prefactor * total
        coupled = a == C ? 1.0 : (a + n) / (C + n)
        coefficient *= coupled * (A + n) * (C - B + n) /
                       ((e + n) * (n + 1)) * xp
    end
    error("right KdF continuation did not converge")
end

function radial_kernel_closed(d, sigma, r, rho)
    0 < sigma < d / 2 || throw(ArgumentError("expected 0<sigma<d/2"))
    hi = max(r, rho)
    lo = min(r, rho)
    hi == 0 && return Inf
    if r == rho
        sigma <= 0.5 && return Inf
        a, b, c = (d - 2sigma) / 2, 1 - sigma, d / 2
        return surface_area_sphere(d - 1) * hi^(2sigma - d) *
               gamma(c) * gamma(c - a - b) / (gamma(c - a) * gamma(c - b))
    end
    z = (lo / hi)^2
    z = min(z, prevfloat(one(z)))
    return surface_area_sphere(d - 1) * hi^(2sigma - d) *
           hyp2f1((d - 2sigma) / 2, 1 - sigma, d / 2, z)
end

function radial_kernel_quad(d, sigma, r, rho; rtol=1e-11)
    lambda = (d - 2sigma) / 2
    if d == 1
        return abs(r - rho)^(2sigma - 1) + (r + rho)^(2sigma - 1)
    elseif d == 2
        return first(quadgk(theta ->
            (r^2 + rho^2 - 2r * rho * cos(theta))^(-lambda),
            0, 2pi; rtol))
    end
    return surface_area_sphere(d - 2) * first(quadgk(theta ->
        sin(theta)^(d - 2) *
        (r^2 + rho^2 - 2r * rho * cos(theta))^(-lambda),
        0, pi; rtol))
end

_pochhammer(x, n) = n == 0 ? 1.0 : prod(x + j for j in 0:(n - 1))

function radial_kernel_harmonic_closed(d, sigma, ell, r, rho)
    lambda = (d - 2sigma) / 2
    hi = max(r, rho)
    lo = min(r, rho)
    return surface_area_sphere(d - 1) * _pochhammer(lambda, ell) /
           _pochhammer(d / 2, ell) * (lo / hi)^ell * hi^(2sigma - d) *
           hyp2f1(lambda + ell, 1 - sigma, d / 2 + ell, (lo / hi)^2)
end

function radial_kernel_harmonic_quad(d, sigma, ell, r, rho; rtol=1e-11)
    lambda = (d - 2sigma) / 2
    if d == 2
        return 2first(quadgk(theta -> cos(ell * theta) *
            (r^2 + rho^2 - 2r * rho * cos(theta))^(-lambda), 0, pi; rtol))
    end
    alpha = (d - 2) / 2
    function gegenbauer_normalized(n, t)
        n == 0 && return 1.0
        Cprev, C = 1.0, 2alpha * t
        for k in 2:n
            Cprev, C = C, (2(k + alpha - 1) * t * C -
                           (k + 2alpha - 2) * Cprev) / k
        end
        return C / _pochhammer(2alpha, n) * gamma(n + 1)
    end
    return surface_area_sphere(d - 2) * first(quadgk(theta ->
        gegenbauer_normalized(ell, cos(theta)) * sin(theta)^(d - 2) *
        (r^2 + rho^2 - 2r * rho * cos(theta))^(-lambda), 0, pi; rtol))
end

# Reference quadrature of the radial reduction. Each piece of (a, b) is parametrised
# by its offset g from the nearest singular point (an endpoint, or the diagonal
# rho = r), with a power substitution g = L t^(1/e) absorbing the algebraic
# singularity. At the endpoints the profile is evaluated from the offset
# (`endpoint_profile(side, g)`, exact for the shell weight); near the diagonal the
# integrand is evaluated in BigFloat with rho = r ± g formed exactly. No mass is
# lost to rounding near the endpoints or the diagonal. `exponents = (p, q)` set the
# endpoint substitutions (any values > -1). For very small orders (sigma below
# about 0.05) the diagonal substitution exponent 1/(2 sigma) becomes extreme and the
# quadrature is slow; the paper uses sigma >= 0.25.
function radial_potential_profile_quad(d, sigma, a, b, r, profile;
                                       rtol=1e-10, atol=1e-13, exponents=(0.0, 0.0),
                                       endpoint_profile=nothing)
    kernel(rho) = radial_kernel_closed(d, sigma, r, rho) * rho^(d - 1)
    prof(side, g) = endpoint_profile === nothing ?
        profile(side == :inner ? a + g : b - g) : endpoint_profile(side, g)
    expo(x) = x < 0 ? 1 + x : 1.0
    ediag = sigma < 0.5 ? 2sigma : 1.0
    function integrate_piece(L, e, value)
        f(t) = t == 0 ? 0.0 : value(L * t^(1 / e)) * L / e * t^(1 / e - 1)
        return first(quadgk(f, 0, 1; rtol, atol))
    end
    inner(L) = integrate_piece(L, expo(exponents[1]), g -> prof(:inner, g) * kernel(a + g))
    outer(L) = integrate_piece(L, expo(exponents[2]), g -> prof(:outer, g) * kernel(b - g))
    function diagonal(L, direction)
        integrate_piece(L, ediag, function (g)
            if g < 1e-3 * L
                setprecision(BigFloat, 128) do
                    rho = big(r) + direction * big(g)
                    # below the working resolution the point is the diagonal itself,
                    # a null set for the integral
                    rho == r ? 0.0 : Float64(profile(rho) * kernel(rho))
                end
            else
                rho = r + direction * g
                profile(rho) * kernel(rho)
            end
        end)
    end
    if a < r < b
        m1, m2 = (a + r) / 2, (r + b) / 2
        integral = inner(m1 - a) + diagonal(r - m1, -1) + diagonal(m2 - r, 1) + outer(b - m2)
    else
        m = (a + b) / 2
        integral = inner(m - a) + outer(b - m)
    end
    return riesz_constant(d, sigma) * integral
end

radial_potential_quad(d, sigma, a, b, r, p, q; kwargs...) =
    radial_potential_profile_quad(d, sigma, a, b, r,
        rho -> shell_profile(rho, a, b, p, q); exponents=(p, q),
        endpoint_profile=(side, g) -> side == :inner ?
            (g * (2a + g))^p * (b^2 - (a + g)^2)^q :
            ((b - g)^2 - a^2)^p * (g * (2b - g))^q,
        kwargs...)

# exp(logw) * 2F1(a, b; c; y) for 0 <= y < 1, summed in log space for large
# nonnegative parameters (no overflow of either factor in long outer sums).
function _weighted_gauss(a, b, c, y, logw)
    if a >= 0 && b >= 0 && c > 0 && max(a, b) > 15
        # larger parameter second: the series' stopping test waits past its peak
        return _scaled_positive_series(min(a, b), max(a, b), c, y, logw)
    end
    return exp(logw) * hyp2f1(a, b, c, y)
end

# Appell F2 form of Proposition riesz:prop:hole (outer radius 1), summed along the
# second index: inner factors 2F1(1 - sigma + k, q + 1; p + q + 2; 1 - alpha^2).
function _hole_normalized(d, sigma, alpha, r, p, q, nterms)
    y = 1 - alpha^2
    logx = 2 * log(r)
    coefficient = 1.0
    total = 0.0
    for k in 0:(nterms - 1)
        logw = k == 0 ? 0.0 : k * logx
        total += coefficient * _weighted_gauss(1 - sigma + k, q + 1, p + q + 2, y, logw)
        coefficient *= ((d - 2sigma) / 2 + k) * (1 - sigma + k) /
                       ((d / 2 + k) * (k + 1))
    end
    prefactor = riesz_constant(d, sigma) * surface_area_sphere(d - 1) / 2 *
                (1 - alpha^2)^(p + q + 1) * beta(p + 1, q + 1)
    return prefactor * total
end

# Kampe de Feriet form of Proposition riesz:prop:exterior (outer radius 1), summed
# along the second index: inner factors 2F1(gamma + k, p + 1; p + q + 2; 1 - alpha^2).
function _exterior_normalized(d, sigma, alpha, r, p, q, nterms)
    y = 1 - alpha^2
    γ = p + q + 1 + d / 2
    logx = 2 * log(alpha / r)
    coefficient = 1.0
    total = 0.0
    for k in 0:(nterms - 1)
        total += coefficient * _weighted_gauss(γ + k, p + 1, p + q + 2, y, k * logx)
        coefficient *= ((d - 2sigma) / 2 + k) * (1 - sigma + k) /
                       ((d / 2 + k) * (k + 1))
    end
    prefactor = riesz_constant(d, sigma) * surface_area_sphere(d - 1) / 2 *
                (1 - alpha^2)^(p + q + 1) * alpha^(2p + d) *
                beta(p + 1, q + 1) * r^(2sigma - d)
    return prefactor * total
end

function _sum_to_tolerance(f; atol=1e-14, rtol=1e-10, maxterms=100_000)
    previous = f(8)
    n = 16
    while n <= maxterms
        current = f(n)
        abs(current - previous) <= atol + rtol * abs(current) && return current
        previous = current
        n *= 2
    end
    error("series did not converge")
end

function hole_potential_truncated(d, sigma, a, b, r, p, q, nterms)
    0 <= r < a || throw(ArgumentError("expected 0<=r<a"))
    return b^(2p + 2q + 2sigma) *
           _hole_normalized(d, sigma, a / b, r / b, p, q, nterms)
end

function exterior_potential_truncated(d, sigma, a, b, r, p, q, nterms)
    r > b || throw(ArgumentError("expected r>b"))
    return b^(2p + 2q + 2sigma) *
           _exterior_normalized(d, sigma, a / b, r / b, p, q, nterms)
end

hole_potential_closed(d, sigma, a, b, r, p, q; kwargs...) =
    _sum_to_tolerance(n -> hole_potential_truncated(d, sigma, a, b, r, p, q, n);
                      kwargs...)

exterior_potential_closed(d, sigma, a, b, r, p, q; kwargs...) =
    _sum_to_tolerance(n -> exterior_potential_truncated(d, sigma, a, b, r, p, q, n);
                      kwargs...)

function _onsupport_normalized_generic(d, sigma, alpha, r, p, q;
                                       atol=1e-14, rtol=1e-11)
    lm = r^2 - alpha^2
    lp = 1 - r^2
    xL, yL = lm / r^2, -lm / lp
    xR, yR = -lp / r^2, -lp / lm
    L0 = beta(1, p + 1) * _kdf_left(1, -q,
        2 - d / 2 - sigma, 1 - sigma, p + 2, 2 - 2sigma, yL, xL; atol, rtol)
    L1 = beta(2sigma, p + 1) * _kdf_left(2sigma, -q,
        sigma, 1 - d / 2 + sigma, p + 1 + 2sigma, 2sigma, yL, xL; atol, rtol)
    R0 = beta(1, q + 1) * _kdf_right(1, -p,
        2 - d / 2 - sigma, 1 - sigma, q + 2, 2 - 2sigma, yR, xR; atol, rtol)
    R1 = beta(2sigma, q + 1) * _kdf_right(2sigma, -p,
        sigma, 1 - d / 2 + sigma, q + 1 + 2sigma, 2sigma, yR, xR; atol, rtol)
    A = gamma(d / 2) * gamma(2sigma - 1) /
        (gamma(sigma) * gamma((d - 2) / 2 + sigma))
    B = gamma(d / 2) * gamma(1 - 2sigma) /
        (gamma((d - 2sigma) / 2) * gamma(1 - sigma))
    value = A * r^(-2 + 2sigma) *
            (lm^(p + 1) * lp^q * L0 + lm^p * lp^(q + 1) * R0) +
            B * r^(-2sigma) *
            (lm^(p + 2sigma) * lp^q * L1 + lm^p * lp^(q + 2sigma) * R1)
    return riesz_constant(d, sigma) * surface_area_sphere(d - 1) / 2 * value
end

# Near a connection order the separated form can lose digits.
function _near_connection_order(sigma)
    return abs(2sigma - round(2sigma)) < 5e-3
end

# Keep the Cauchy circle inside 0 < Re(τ) < d/2. The Riesz constant has
# a genuine pole at d/2, even though the interior connection orders are removable.
function _removable_order_value(f, d, sigma; radius=1e-2, npoints=64)
    radius = min(radius, sigma / 4, (d / 2 - sigma) / 4)
    value = sum(f(sigma + radius * cis(2π * k / npoints)) for k in 0:(npoints - 1)) / npoints
    abs(imag(value)) <= 1e-8 * max(1.0, abs(real(value))) ||
        error("removable-order Cauchy mean has unresolved imaginary part $(imag(value))")
    return real(value)
end

function onsupport_potential_closed(d, sigma, a, b, r, p, q; kwargs...)
    0 < sigma < d / 2 || throw(ArgumentError("expected 0<sigma<d/2"))
    a < r < b || throw(ArgumentError("expected a<r<b"))
    alpha, R = a / b, r / b
    scale = b^(2p + 2q + 2sigma)
    f(tau) = b^(2p + 2q + 2tau) *
             _onsupport_normalized_generic(d, tau, alpha, R, p, q; kwargs...)
    return _near_connection_order(sigma) ? _removable_order_value(f, d, sigma) :
           scale * _onsupport_normalized_generic(d, sigma, alpha, R, p, q; kwargs...)
end

function riesz_potential_closed(d, sigma, a, b, r, p, q; kwargs...)
    r < a && return hole_potential_closed(d, sigma, a, b, r, p, q; kwargs...)
    r > b && return exterior_potential_closed(d, sigma, a, b, r, p, q; kwargs...)
    a < r < b && return onsupport_potential_closed(d, sigma, a, b, r, p, q; kwargs...)
    return NaN
end


# ---- Theorem "Polynomial shell reduction" (Part II): difference of balls ----

# Reciprocal Gamma as an entire function (zero at the poles of Gamma).
_rgamma(x) = (x <= 0 && isinteger(x)) ? 0.0 : 1 / SpecialFunctions.gamma(x)

# Monomial coefficients of P_{p,q,α}(z) = (z-α^2)^p (1-z)^q and the Jacobi
# connection coefficients C_k^{(R)}, β = d/2 - 1 (Part I, eq:polynomialconnections).
function _polynomial_coefficients(p::Integer, q::Integer, a)
    [sum(binomial(p, i) * binomial(q, h - i) * (-a^2)^(p - i) * (-1)^(h - i)
         for i in max(0, h - q):min(p, h)) for h in 0:(p + q)]
end
function _polynomial_connections(d, p::Integer, q::Integer, a, R)
    β = d / 2 - 1
    ah = _polynomial_coefficients(p, q, a)
    [(2k + β + 1) * sum(ah[h + 1] * R^(2h) * binomial(h, k) * beta(β + h + 1, k + 1)
                        for h in k:(p + q)) for k in 0:(p + q)]
end

# Riesz ball blocks J^in, J^out (riesz:eq:rieszpolynomialballinside/outside).
_riesz_block_in(d, σ, k, t) = (-1)^k * 4.0^(-σ) * SpecialFunctions.gamma(d / 2 + k - σ) /
    (SpecialFunctions.gamma(d / 2) * SpecialFunctions.gamma(k + σ + 1)) *
    hyp2f1(-σ - k, d / 2 + k - σ, d / 2, t^2)
_riesz_block_out(d, σ, k, t) = (-1)^k * 4.0^(-σ) * SpecialFunctions.gamma(d / 2 + k - σ) *
    _rgamma(σ - k) / SpecialFunctions.gamma(d / 2 + 2k + 1) * t^(-d - 2k + 2σ) *
    hyp2f1(k - σ + 1, d / 2 + k - σ, d / 2 + 2k + 1, t^(-2))

"""
    polynomial_shell_potential(d, σ, a, r, p, q)

Riesz potential of `(|x|^2-a^2)^p (1-|x|^2)^q 1_{a<|x|<1}` for `p, q ∈ N0` and
`0 < σ < d/2`, by the difference-of-balls theorem (finite Gauss sums). The outer
radius is fixed to 1 (unlike the `(a, b)` signatures elsewhere; rescale with the
dilation identity otherwise). Returns `NaN` at `r ∈ {a, 1}`.
"""
function polynomial_shell_potential(d, σ, a, r, p::Integer, q::Integer)
    0 < σ < d / 2 || throw(ArgumentError("expected 0 < σ < d/2"))
    0 < a < 1 || throw(ArgumentError("expected 0 < a < 1"))
    (r == a || r == 1) && return NaN
    C1 = _polynomial_connections(d, p, q, a, 1.0)
    Ca = _polynomial_connections(d, p, q, a, a)
    K = 0:(p + q)
    outer = r < 1 ? sum(C1[k + 1] * _riesz_block_in(d, σ, k, r) for k in K) :
                    sum(C1[k + 1] * _riesz_block_out(d, σ, k, r) for k in K)
    inner = r < a ? sum(Ca[k + 1] * _riesz_block_in(d, σ, k, r / a) for k in K) :
                    sum(Ca[k + 1] * _riesz_block_out(d, σ, k, r / a) for k in K)
    return outer - a^(2σ) * inner
end

"""
    uniform_shell_potential(d, σ, a, r)

Riesz potential of the shell indicator `1_{a<|x|<1}` (Corollary "Uniform shell").
"""
uniform_shell_potential(d, σ, a, r) = polynomial_shell_potential(d, σ, a, r, 0, 0)

end
