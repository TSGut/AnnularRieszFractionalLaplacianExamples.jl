module FractionalLaplacian

using Gamma: gamma
using HypergeometricFunctions: _₂F₁, _₃F₂
using QuadGK: quadgk
using SpecialFunctions: beta, digamma
import SpecialFunctions

export surface_area_sphere,
    hyp2f1,
    appellf1,
    appellf1_euler,
    integrate,
    radial_kernel_closed,
    radial_kernel_half_closed,
    radial_kernel_quad,
    radial_kernel_harmonic_closed,
    radial_kernel_harmonic_quad,
    radial_kernel_connform,
    gegenbauer_normalized,
    inner_tail_closed,
    inner_tail_quad,
    outer_tail_closed,
    outer_tail_quad,
    uniform_shell_action,
    two_endpoint_block_closed,
    two_endpoint_block_quad,
    exterior_pf_closed,
    exterior_pf_stable,
    exterior_pf_quad,
    ball_limit_block_closed,
    ball_limit_block_quad,
    fractional_laplacian_constant,
    shell_profile,
    shell_profile_derivative,
    diagonal_singularity_constant,
    singular_finite_part_A,
    self_energy_regularized,
    radial_action_regularized,
    self_energy_pv_cutoff,
    radial_action_pv_cutoff,
    self_energy_formal_appell_series,
    radial_action_formal_appell_series,
    hyp3f2_grouped_integral,
    kdf_block,
    kdf_block_pfaff_appell,
    kdf_block_integral,
    self_energy_closed,
    self_energy_closed_half,
    self_energy_closed_half_cauchy,
    self_energy_closed_halfinteger_cauchy,
    radial_action_closed,
    radial_action_closed_half,
    self_energy_half,
    radial_action_half,
    self_energy_pv_cutoff_logsub,
    self_energy_pv_extrapolated,
    radial_action_pv_extrapolated,
    hole_pf_closed,
    hole_pf_quad,
    hole_action_closed,
    ball_action_continued,
    local_power_laplacian,
    polynomial_shell_action,
    hole_volume_coefficients,
    small_hole_expansion,
    relerr

const DEFAULT_RTOL = 1e-12
const DEFAULT_ATOL = 1e-14

surface_area_sphere(m::Real) = 2 * π^((m + 1) / 2) / gamma((m + 1) / 2)

relerr(a, b) = abs(a - b) / max(abs(b), eps(float(real(b))))

# The signed Gamma form continues the usual positive constant past s=1.
fractional_laplacian_constant(d, s) = -4^s * gamma(d / 2 + s) / (π^(d / 2) * gamma(-s))

# A single diagonal subtraction is integrable only for s in (0,1).
FINITE_PART_RANGE_MSG(s) =
    "finite-part evaluator is an s ∈ (0,1) device (single diagonal subtraction); s=$s is out of range"

function shell_profile(ρ, a, b, p, q)
    (a < ρ < b) || return zero(float(ρ + a + b + p + q))
    return (ρ^2 - a^2)^p * (b^2 - ρ^2)^q
end

function shell_profile_derivative(ρ, a, b, p, q)
    fρ = shell_profile(ρ, a, b, p, q)
    return 2ρ * fρ * (p / (ρ^2 - a^2) - q / (b^2 - ρ^2))
end

_isnonposint(x::Real) = x <= 0 && isinteger(x)
_isnonposint(x::Complex) = iszero(imag(x)) && _isnonposint(real(x))

function _gauss_series(a, b, c, z; atol=1e-15, rtol=1e-15, maxterms=20_000)
    term = one(float(z))
    total = term
    for n in 0:(maxterms - 1)
        term *= (a + n) * (b + n) / ((c + n) * (n + 1)) * z
        total_old = total
        total += term
        (abs(term) <= atol + rtol * abs(total) || total == total_old) && return total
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

function hyp2f1(a, b, c, z; atol=1e-15, rtol=1e-15, maxterms=20_000)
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

function appellf1(α, β1, β2, γ, x, y; atol=1e-15, rtol=1e-15, maxterms=2_000)
    total = zero(float(x + y)) + 1
    row = one(total)
    for m in 0:maxterms
        if m > 0
            row *= (α + m - 1) * (β1 + m - 1) / ((γ + m - 1) * m) * x
        end
        term = row
        rowsum = term
        for n in 0:(maxterms - m - 1)
            term *= (α + m + n) * (β2 + n) / ((γ + m + n) * (n + 1)) * y
            rowsum += term
            if abs(term) <= atol + rtol * abs(rowsum)
                break
            end
        end
        if m == 0
            total = rowsum
        else
            total += rowsum
        end
        if abs(row) <= atol + rtol * abs(total)
            return total
        end
    end
    error("appellf1 did not converge for (x,y)=($x,$y) after $maxterms outer terms")
end

function appellf1_euler(α, β1, β2, γ, x, y; kwargs...)
    prefactor = 1 / beta(α, γ - α)
    left_exp = α - 1
    right_exp = γ - α - 1
    integrand(t) = _endpoint_power(t, left_exp) * _endpoint_power(1 - t, right_exp) *
                   (1 - x * t)^(-β1) * (1 - y * t)^(-β2)
    return prefactor * integrate(integrand, 0, 1; kwargs...)
end

function _endpoint_power(x, a)
    if x == 0
        abs(a) < 1e-12 && return 1.0
        a > 0 && return 0.0
    end
    return x^a
end

integrate(f, a::Real, b::Real; atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL, kwargs...) =
    first(quadgk(f, a, b; atol, rtol))

_simpson(a, b, fa, fc, fb) = (b - a) * (fa + 4fc + fb) / 6

function _adaptive_simpson(f, a, b, fa, fc, fb, whole, atol, rtol, depth)
    c = (a + b) / 2
    left_mid = (a + c) / 2
    right_mid = (c + b) / 2
    flm = f(left_mid)
    frm = f(right_mid)
    left = _simpson(a, c, fa, flm, fc)
    right = _simpson(c, b, fc, frm, fb)
    refined = left + right
    if depth <= 0 || abs(refined - whole) <= 15(atol + rtol * abs(refined))
        return refined + (refined - whole) / 15
    end
    return _adaptive_simpson(f, a, c, fa, flm, fc, left, atol / 2, rtol, depth - 1) +
           _adaptive_simpson(f, c, b, fc, frm, fb, right, atol / 2, rtol, depth - 1)
end

function _diagonal_integral(f, a, b; atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL, maxdepth=30, kwargs...)
    c = (a + b) / 2
    fa, fc, fb = f(a), f(c), f(b)
    whole = _simpson(a, b, fa, fc, fb)
    return _adaptive_simpson(f, a, b, fa, fc, fb, whole, atol, rtol, maxdepth)
end

function radial_kernel_closed(d, s, r, ρ)
    λ = (d + 2s) / 2
    lo = min(r, ρ)
    hi = max(r, ρ)
    return surface_area_sphere(d - 1) * hi^(-(d + 2s)) *
           hyp2f1(λ, s + 1, d / 2, (lo / hi)^2)
end

function radial_kernel_half_closed(d, r, ρ)
    R = max(r, ρ)
    z = (min(r, ρ) / R)^2
    return surface_area_sphere(d - 1) * R^(-(d + 1)) * (1 - z)^(-2) *
           hyp2f1(-1 / 2, (d - 3) / 2, d / 2, z)
end

function radial_kernel_quad(d, s, r, ρ; kwargs...)
    λ = (d + 2s) / 2
    if d == 2
        return integrate(θ -> (r^2 + ρ^2 - 2r * ρ * cos(θ))^(-λ), 0, 2π; kwargs...)
    end
    return surface_area_sphere(d - 2) *
           integrate(
               θ -> sin(θ)^(d - 2) * (r^2 + ρ^2 - 2r * ρ * cos(θ))^(-λ),
               0,
               π;
               kwargs...,
           )
end

pochhammer(x, n) = n == 0 ? one(float(x)) : prod(x + i for i in 0:(n - 1))

# Normalized Gegenbauer polynomial, with the Chebyshev limit at d=2.
function gegenbauer_normalized(l::Integer, α, t)
    l == 0 && return one(float(t))
    if abs(α) < 1e-14
        return cos(l * acos(clamp(t, -1, 1)))
    end
    Cm = one(float(t))
    C = 2α * t
    for n in 2:l
        C, Cm = (2 * (n + α - 1) * t * C - (n + 2α - 2) * Cm) / n, C
    end
    return C / pochhammer(2α, l) * factorial(l)
end

# Degree-l solid-harmonic radial kernel from the dimension shift.
function radial_kernel_harmonic_closed(d, s, l, r, ρ)
    λ = (d + 2s) / 2
    lo = min(r, ρ)
    hi = max(r, ρ)
    return surface_area_sphere(d - 1) * pochhammer(λ, l) / pochhammer(d / 2, l) *
           (lo / hi)^l * hi^(-(d + 2s)) * hyp2f1(λ + l, s + 1, d / 2 + l, (lo / hi)^2)
end

function radial_kernel_harmonic_quad(d, s, l, r, ρ; kwargs...)
    λ = (d + 2s) / 2
    α = (d - 2) / 2
    if d == 2
        return 2 * integrate(
            θ -> cos(l * θ) * (r^2 + ρ^2 - 2r * ρ * cos(θ))^(-λ), 0, π; kwargs...)
    end
    return surface_area_sphere(d - 2) * integrate(
        θ -> sin(θ)^(d - 2) * (r^2 + ρ^2 - 2r * ρ * cos(θ))^(-λ) *
             gegenbauer_normalized(l, α, cos(θ)),
        0, π; kwargs...)
end

# Gauss connection form separating the diagonal singularity, for rho < r.
function radial_kernel_connform(d, s, r, ρ)
    ρ < r || throw(ArgumentError("connection form is stated for ρ < r"))
    λ = (d + 2s) / 2
    w = 1 - (ρ / r)^2
    ϱ = gamma(d / 2) * gamma(-1 - 2s) / (gamma(-s) * gamma(d / 2 - s - 1))
    κ = gamma(d / 2) * gamma(1 + 2s) / (gamma(λ) * gamma(1 + s))
    regular = ϱ * hyp2f1(λ, s + 1, 2s + 2, w)
    singular = κ * w^(-1 - 2s) * hyp2f1(-s, d / 2 - s - 1, -2s, w)
    return surface_area_sphere(d - 1) * r^(-(d + 2s)) * (regular + singular)
end

function inner_tail_closed(d, s, a, r)
    λ = (d + 2s) / 2
    return surface_area_sphere(d - 1) * a^d / d * r^(-(d + 2s)) *
           hyp2f1(λ, s + 1, d / 2 + 1, a^2 / r^2)
end

inner_tail_quad(d, s, a, r; kwargs...) =
    integrate(ρ -> radial_kernel_closed(d, s, r, ρ) * ρ^(d - 1), 0, a; kwargs...)

function outer_tail_closed(d, s, b, r)
    λ = (d + 2s) / 2
    return surface_area_sphere(d - 1) * b^(-2s) / (2s) *
           hyp2f1(λ, s, d / 2, r^2 / b^2)
end

function outer_tail_quad(d, s, b, r; kwargs...)
    λ = (d + 2s) / 2
    zmax = (r^2 / b^2)^s
    factor = surface_area_sphere(d - 1) * r^(-2s) / (2s)
    return factor * integrate(z -> hyp2f1(λ, s + 1, d / 2, z^(1 / s)), 0, zmax; kwargs...)
end

function uniform_shell_action(d, s, a, b, r)
    0 < a < b || throw(ArgumentError("the shell radii must satisfy 0 < a < b"))
    r >= 0 || throw(ArgumentError("the evaluation radius must be nonnegative"))
    constant = fractional_laplacian_constant(d, s)
    if r < a
        return -constant *
               (outer_tail_closed(d, s, a, r) - outer_tail_closed(d, s, b, r))
    elseif r > b
        return -constant *
               (inner_tail_closed(d, s, b, r) - inner_tail_closed(d, s, a, r))
    elseif a < r < b
        return constant *
               (inner_tail_closed(d, s, a, r) + outer_tail_closed(d, s, b, r))
    end
    return NaN
end

function two_endpoint_block_quad(a, b, r, p, q, γ, σ; kwargs...)
    a2 = a^2
    b2 = b^2
    r2 = r^2
    return integrate(
        u -> (u - a2)^p * (b2 - u)^q * u^γ * (r2 - u)^(-σ),
        a2,
        b2;
        kwargs...,
    )
end

function two_endpoint_block_closed(a, b, r, p, q, μ, λ)
    a2 = a^2
    b2 = b^2
    gap = b2 - a2
    x1 = -gap / a2
    x2 = gap / (r^2 - a2)
    # The double series converges only for |x1| < 1, i.e. a^2 > b^2/2; the Euler
    # integral covers every 0 < a < b < r (x1 < 0 < x2 < 1).
    return gap^(p + q + 1) * a^(2μ) * (r^2 - a2)^(-λ) * beta(p + 1, q + 1) *
           appellf1_euler(p + 1, -μ, λ, p + q + 2, x1, x2)
end

function exterior_pf_quad(d, s, a, b, r, p, q; kwargs...)
    a2 = a^2
    b2 = b^2
    λ = (d + 2s) / 2
    return surface_area_sphere(d - 1) / 2 * r^(-(d + 2s)) *
           integrate(
               u -> (u - a2)^p * (b2 - u)^q * u^((d - 2) / 2) *
                    hyp2f1(λ, s + 1, d / 2, u / r^2),
               a2,
               b2;
               kwargs...,
           )
end

# exp(logw) * 2F1(a, b; c; y) for 0 <= y < 1. For large nonnegative parameters every
# Maclaurin term is positive and the weight is absorbed in log space, so neither
# factor overflows when the outer series needs many terms.
function _weighted_gauss(a, b, c, y, logw)
    if a >= 0 && b >= 0 && c > 0 && max(a, b) > 15
        # larger parameter second: the series' stopping test waits past its peak
        return _scaled_positive_series(min(a, b), max(a, b), c, y, logw)
    end
    return exp(logw) * hyp2f1(a, b, c, y)
end

# Kampe de Feriet form of Proposition prop:exterior, summed along the second index:
# inner Gauss factors 2F1(gamma + k, p + 1; p + q + 2; 1 - a^2/b^2) with argument in [0,1).
function exterior_pf_closed(d, s, a, b, r, p, q; atol=1e-15, rtol=1e-15, maxterms=20_000)
    r > b || throw(ArgumentError("expected r > b"))
    λ = (d + 2s) / 2
    γ = p + q + 1 + d / 2
    y = 1 - a^2 / b^2
    prefactor = surface_area_sphere(d - 1) / 2 * (b^2 - a^2)^(p + q + 1) *
                a^(2p + d) * b^(-2p - 2) * beta(p + 1, q + 1) * r^(-(d + 2s))
    logz = 2 * log(a / r)
    total = 0.0
    coeff = 1.0
    for k in 0:(maxterms - 1)
        if k > 0
            n = k - 1
            coeff *= (λ + n) * (s + 1 + n) / ((d / 2 + n) * k)
        end
        term = coeff * _weighted_gauss(γ + k, p + 1, p + q + 2, y, k * logz)
        total += term
        if k > 5 && abs(prefactor * term) <= atol + rtol * abs(prefactor * total)
            return prefactor * total
        end
    end
    error("exterior_pf_closed did not converge after $maxterms terms")
end

# Independent route: the pre-Pfaff inner factor, 2F1(-(d-2)/2 - k, p+1; p+q+2; y) with
# y = -(b^2-a^2)/a^2, evaluated by its Euler integral (stable for odd d and |y| >= 1).
function exterior_pf_stable(d, s, a, b, r, p, q; atol=1e-15, rtol=1e-15, maxterms=20_000, kwargs...)
    λ = (d + 2s) / 2
    η = (d - 2) / 2
    y = -(b^2 - a^2) / a^2
    prefactor = surface_area_sphere(d - 1) / 2 * (b^2 - a^2)^(p + q + 1) *
                a^(d - 2) * beta(p + 1, q + 1) * r^(-(d + 2s))
    z = a^2 / r^2
    # z^k (1 - y t)^(η+k) = z^(-η) (z (1 - y t))^(η+k), with 0 < z (1 - y t) <= 1/r^2 < 1,
    # so the integrand stays bounded as k grows (no overflow as r -> b^+).
    inner(k) = integrate(t -> t^p * (1 - t)^q * z^(-η) * (z * (1 - y * t))^(η + k), 0, 1;
                         kwargs...) / beta(p + 1, q + 1)
    total = 0.0
    coeff = 1.0
    for k in 0:(maxterms - 1)
        if k > 0
            n = k - 1
            coeff *= (λ + n) * (s + 1 + n) / ((d / 2 + n) * k)
        end
        term = coeff * inner(k)
        total += term
        if abs(prefactor * term) <= atol + rtol * abs(prefactor * total)
            return prefactor * total
        end
    end
    error("exterior_pf_stable did not converge after $maxterms terms")
end

function ball_limit_block_quad(b, r, p, q, γ, σ; kwargs...)
    return integrate(
        u -> u^(p + γ) * (b^2 - u)^q * (r^2 - u)^(-σ),
        0,
        b^2;
        kwargs...,
    )
end

function ball_limit_block_closed(b, r, p, q, γ, σ)
    return b^(2(p + γ + q + 1)) * r^(-2σ) * beta(p + γ + 1, q + 1) *
           hyp2f1(σ, p + γ + 1, p + γ + q + 2, b^2 / r^2)
end

function self_energy_pv_cutoff(d, s, a, b, r, p, q, δ; kwargs...)
    0 < s < 1 || throw(ArgumentError(FINITE_PART_RANGE_MSG(s)))
    a < r < b || throw(ArgumentError("expected a < r < b"))
    0 < δ < min(r - a, b - r) || throw(ArgumentError("expected 0 < δ < min(r-a,b-r)"))
    fr = shell_profile(r, a, b, p, q)
    integrand(ρ) = (fr - shell_profile(ρ, a, b, p, q)) *
                   radial_kernel_closed(d, s, r, ρ) * ρ^(d - 1)
    left = integrate(integrand, a, r - δ; kwargs...)
    right = integrate(integrand, r + δ, b; kwargs...)
    return left + right
end

# C_{d,s} of Lemma "Diagonal singularity"; this form is valid for every d >= 1 (C_{1,s} = 1).
function diagonal_singularity_constant(d, s)
    return surface_area_sphere(d - 1) * 2^(-1 - 2s) * SpecialFunctions.gamma(d / 2 * one(s)) *
           SpecialFunctions.gamma(1 + 2s) /
           (SpecialFunctions.gamma((d + 2s) / 2) * SpecialFunctions.gamma(s + 1))
end

function singular_finite_part_A(s, a, b, r)
    Lm = r - a
    Lp = b - r
    if abs(s - 1 / 2) < 100eps(float(s))
        return log(Lp / Lm)
    end
    return (Lp^(1 - 2s) - Lm^(1 - 2s)) / (1 - 2s)
end

const _DIAGONAL_PRECISION = 160

# Profile f(ρ) = F(ρ^2), F(t) = (t - c)^P (b2 - t)^Q, with f'(r) and f''(r).
function _profile_jet(r, c, P, Q, b2)
    t = r^2
    F = (t - c)^P * (b2 - t)^Q
    G1 = P / (t - c) - Q / (b2 - t)
    G2 = G1^2 - P / (t - c)^2 - Q / (b2 - t)^2
    return F, 2r * F * G1, 2F * G1 + 4t * F * G2
end

# pv ∫_lo^hi (f(r) - f(ρ)) M_{d,s}(r,ρ) dρ for f(ρ) = (ρ^2 - c)^P (b2 - ρ^2)^Q, smooth
# near ρ = r, for 0 < s < 1 (Remark "A second-order form for numerical evaluation").
# The diagonal subtraction is applied only on the symmetric window |h| < δ,
# δ = min(r - lo, hi - r)/2, where the Taylor terms are small: with h = ρ - r and
# M = C|h|^{-1-2s} + C1 h|h|^{-1-2s} + E (Lemma "Diagonal singularity"),
#   pv = ∫_{|h|<δ} g(h) dh - (C f''/2 + C1 f') B_δ + ∫_{lo}^{r-δ} + ∫_{r+δ}^{hi} (f(r)-f)M,
#   g = (f(r)-f)(M - C|h|^{-1-2s} - C1 h|h|^{-1-2s}) + C (f(r)-f+f'h+f''h^2/2)|h|^{-1-2s}
#       + C1 (f(r)-f+f'h) h|h|^{-1-2s},   B_δ = ∫_{|h|<δ}|h|^{1-2s} dh = 2δ^{2-2s}/(2-2s);
# the odd counterterm vanishes on the symmetric window. The integrand g is bounded
# for s < 1; its cancelling terms are evaluated in BigFloat close to the diagonal.
# Keeping the window local avoids the cancellation that a global counterterm
# suffers when r is close to an endpoint (f' and f'' large).
function _regularized_diagonal_pv(d, s, lo, r, hi, c, P, Q, b2;
                                  rtol=1e-12, atol=0.0, maxdepth=nothing, kwargs...)
    0 < s < 1 || throw(ArgumentError(FINITE_PART_RANGE_MSG(s)))
    δ = min(r - lo, hi - r) / 2
    hb = min(0.2 * δ, 0.05)
    integrand64, integrandbig = setprecision(BigFloat, _DIAGONAL_PRECISION) do
        map((Float64, BigFloat)) do T
            local R, S = T(r), T(s)
            local cc, PP, QQ, B2 = T(c), T(P), T(Q), T(b2)
            f(ρ) = (ρ^2 - cc)^PP * (B2 - ρ^2)^QQ
            local fr, f1, f2 = _profile_jet(R, cc, PP, QQ, B2)
            local C = diagonal_singularity_constant(d, S)
            local C1 = (d - 1) / (2R) * C
            function g(H)
                ρ = R + H
                ah = abs(H)
                w = ah^(-1 - 2S)
                num = fr - f(ρ)
                M = radial_kernel_closed(d, S, R, ρ) * ρ^(d - 1)
                return num * (M - C * w - C1 * H * w) +
                       C * (num + f1 * H + f2 * H^2 / 2) * w +
                       C1 * (num + f1 * H) * H * w
            end
            g
        end
    end
    # g is bounded and vanishes at h = 0, so intervals below 1e-25 δ contribute nothing.
    near(σ) = quadgk(h -> h < 1e-25 * δ ? 0.0 :
                     h < hb ? setprecision(() -> Float64(integrandbig(σ * big(h))), BigFloat,
                                           _DIAGONAL_PRECISION) :
                              Float64(integrand64(σ * h)),
                     0, hb, δ; rtol=rtol, atol=atol)[1]
    fprof(ρ) = (ρ^2 - c)^P * (b2 - ρ^2)^Q
    frv = fprof(r)
    farint(ρ) = (frv - fprof(ρ)) * radial_kernel_closed(d, s, r, ρ) * ρ^(d - 1)
    far = quadgk(farint, lo, r - δ; rtol=rtol, atol=atol)[1] +
          quadgk(farint, r + δ, hi; rtol=rtol, atol=atol)[1]
    _, f1r, f2r = _profile_jet(r, c, P, Q, b2)
    Cr = diagonal_singularity_constant(d, s)
    C1r = (d - 1) / (2r) * Cr
    Bδ = 2δ^(2 - 2s) / (2 - 2s)
    return Float64(near(-1) + near(1) + far - (Cr * f2r / 2 + C1r * f1r) * Bδ)
end

function self_energy_regularized(d, s, a, b, r, p, q; kwargs...)
    0 < s < 1 || throw(ArgumentError(FINITE_PART_RANGE_MSG(s)))
    a < r < b || throw(ArgumentError("expected a < r < b"))
    return _regularized_diagonal_pv(d, s, a, r, b, a^2, p, q, b^2; kwargs...)
end

function radial_action_regularized(d, s, a, b, r, p, q; include_constant=true, kwargs...)
    fr = shell_profile(r, a, b, p, q)
    tails = inner_tail_closed(d, s, a, r) + outer_tail_closed(d, s, b, r)
    self = self_energy_regularized(d, s, a, b, r, p, q; kwargs...)
    value = fr * tails + self
    return include_constant ? fractional_laplacian_constant(d, s) * value : value
end

function radial_action_pv_cutoff(d, s, a, b, r, p, q, δ; include_constant=true, kwargs...)
    fr = shell_profile(r, a, b, p, q)
    tails = inner_tail_closed(d, s, a, r) + outer_tail_closed(d, s, b, r)
    self = self_energy_pv_cutoff(d, s, a, b, r, p, q, δ; kwargs...)
    value = fr * tails + self
    return include_constant ? fractional_laplacian_constant(d, s) * value : value
end

function _pminus_term(d, s, a, b, r, p, q, k; kwargs...)
    λ = (d + 2s) / 2
    η = (d - 2) / 2
    Lm = r^2 - a^2
    A = _hypergeom_coeff(λ, s + 1, d / 2, k)
    prefactor = surface_area_sphere(d - 1) / 2 * r^(-(d + 2s)) *
                Lm^(p + 1) * (b^2 - a^2)^q * a^(d - 2) * beta(p + 1, 1)
    return prefactor * A * (a^2 / r^2)^k *
           appellf1_euler(
               p + 1,
               -η - k,
               -q,
               p + 2,
               -Lm / a^2,
               Lm / (b^2 - a^2);
               kwargs...,
           )
end

function _pplus_term(d, s, a, b, r, p, q, k; kwargs...)
    λ = (d + 2s) / 2
    Lm = r^2 - a^2
    Lp = b^2 - r^2
    A = _hypergeom_coeff(λ, s + 1, d / 2, k)
    prefactor = surface_area_sphere(d - 1) / 2 * Lm^p * Lp^(q + 1) *
                r^(-2s - 2) * beta(1, q + 1)
    return prefactor * A *
           appellf1_euler(
               1,
               -p,
               s + 1 + k,
               q + 2,
               -Lp / Lm,
               -Lp / r^2;
               kwargs...,
           )
end

function _hypergeom_coeff(a, b, c, k)
    coeff = 1.0
    for n in 0:(k - 1)
        coeff *= (a + n) * (b + n) / ((c + n) * (n + 1))
    end
    return coeff
end

function self_energy_formal_appell_series(d, s, a, b, r, p, q; nterms=100, kwargs...)
    fr = shell_profile(r, a, b, p, q)
    total = 0.0
    for k in 0:(nterms - 1)
        p0 = _pminus_term(d, s, a, b, r, 0.0, 0.0, k; kwargs...) +
             _pplus_term(d, s, a, b, r, 0.0, 0.0, k; kwargs...)
        pf = _pminus_term(d, s, a, b, r, p, q, k; kwargs...) +
             _pplus_term(d, s, a, b, r, p, q, k; kwargs...)
        total += fr * p0 - pf
    end
    return total
end

function radial_action_formal_appell_series(d, s, a, b, r, p, q; include_constant=true, kwargs...)
    fr = shell_profile(r, a, b, p, q)
    tails = inner_tail_closed(d, s, a, r) + outer_tail_closed(d, s, b, r)
    self = self_energy_formal_appell_series(d, s, a, b, r, p, q; kwargs...)
    value = fr * tails + self
    return include_constant ? fractional_laplacian_constant(d, s) * value : value
end

function hyp3f2_grouped_integral(a, b, A, B, C, z; rtol=1e-12, kwargs...)
    # Euler grouping of 3F2(a,A,B; a+b,C; z).
    a > 0 && b > 0 || throw(ArgumentError("requires a, b > 0"))
    integrand(t) = _endpoint_power(t, a - 1) * _endpoint_power(1 - t, b - 1) *
                   hyp2f1(A, B, C, z * t)
    return integrate(integrand, 0, 1; rtol=rtol, kwargs...) / beta(a, b)
end

# KdF resummation, Pfaff-Appell continuation, and independent finite-part integral.
function kdf_block(a, ν, A, B, e, C, y, x; atol=1e-15, rtol=1e-14, maxterms=200_000)
    abs(x) < 1 || throw(ArgumentError("kdf_block resummation requires |x| < 1"))
    coef = 1.0
    total = 0.0
    for n in 0:(maxterms - 1)
        term = coef * hyp2f1(a + n, ν, e + n, y)
        isfinite(term) || error("kdf_block: nonfinite term at n=$n for (y,x)=($y,$x)")
        total += term
        if n > 8 && abs(term) <= atol + rtol * abs(total)
            return total
        end
        coef *= (a + n) * (A + n) * (B + n) / ((e + n) * (C + n) * (n + 1)) * x
    end
    error("kdf_block did not converge for (y,x)=($y,$x) after $maxterms terms")
end

_pfaff_appell_slow(xp, yp) = min(xp, yp) > 0.85 || max(xp, yp) > 0.995

function kdf_block_pfaff_appell(a, ν, A, B, e, C, y, x;
                                atol=1e-15, rtol=1e-13, maxterms=200_000,
                                appell_maxterms=10_000)
    x < 0 && y <= 0 ||
        throw(ArgumentError("Pfaff-Appell continuation requires x < 0 and y <= 0"))
    xp = x / (x - 1)
    yp = y / (y - 1)
    # Near the inner circle both transformed arguments approach 1 and the Appell
    # series loses accuracy or fails to converge; use the Euler integral form there.
    # Cauchy averaging uses complex orders. Only the real parts determine
    # endpoint integrability, but the integral must retain the full parameters.
    if _pfaff_appell_slow(xp, yp) && real(e - a) > 0 && -2 < real(a)
        @warn "Pfaff-Appell series converges slowly near the inner circle; using the Euler integral form (slower and possibly less accurate)" maxlog=1
        value = kdf_block_integral(a, ν, A, B, e, C, y, x; rtol=1e-13)
        isfinite(value) ||
            error("Pfaff-Appell KdF: Euler integral fallback is not finite for (y,x)=($y,$x); " *
                  "the evaluation point is too close to the inner circle")
        return value
    end
    prefactor = (1 - y)^(-ν) * (1 - x)^(-A)
    coefficient = one(a + A + B + e + C + x + y)
    total = zero(coefficient)
    for n in 0:(maxterms - 1)
        term = coefficient * appellf1(e - a, ν, A + n, e + n, yp, xp;
                                       atol=atol, rtol=rtol,
                                       maxterms=appell_maxterms)
        isfinite(term) ||
            error("Pfaff-Appell KdF: nonfinite term at n=$n for (y,x)=($y,$x)")
        total += term
        if n > 8 && abs(term) <= atol + rtol * abs(total)
            return prefactor * total
        end
        coupled_ratio = a == C ? one(a + C) : (a + n) / (C + n)
        coefficient *= coupled_ratio * (A + n) * (C - B + n) /
                       ((e + n) * (n + 1)) * xp
    end
    error("Pfaff-Appell KdF continuation did not converge for (y,x)=($y,$x)")
end

function _kdf_integrand_taylor(b0, ν, A, B, C, y, x, J)
    # Taylor coefficients of the nonsingular part of the integrand at zero.
    T = promote_type(Float64, typeof(b0), typeof(ν), typeof(A), typeof(B), typeof(C))
    u = zeros(T, J + 1); v = zeros(T, J + 1); w = zeros(T, J + 1)
    u[1] = v[1] = w[1] = 1.0
    for j in 1:J
        u[j + 1] = u[j] * (j - b0) / j
        v[j + 1] = v[j] * (ν + j - 1) * y / j
        w[j + 1] = w[j] * (A + j - 1) * (B + j - 1) * x / ((C + j - 1) * j)
    end
    uv = zeros(T, J + 1)
    for i in 0:J, j in 0:(J - i)
        uv[i + j + 1] += u[i + 1] * v[j + 1]
    end
    g = zeros(T, J + 1)
    for i in 0:J, j in 0:(J - i)
        g[i + j + 1] += uv[i + 1] * w[j + 1]
    end
    return g
end

function kdf_block_integral(a, ν, A, B, e, C, y, x; rtol=1e-11, maxdepth=36, nseries=80, kwargs...)
    b0 = e - a
    real(b0) > 0 || throw(ArgumentError("requires Re(e - a) > 0"))
    (x < 1 && y < 1) || throw(ArgumentError("requires x, y < 1"))
    g(t) = (1 - t)^(b0 - 1) * (1 - y * t)^(-ν) * hyp2f1(A, B, C, x * t)
    if real(a) > 0
        integrand(t) = _endpoint_power(t, a - 1) * g(t)
        val = integrate(integrand, 0, 1; rtol=rtol, maxdepth=maxdepth, kwargs...)
    else
        -2 < real(a) < 0 || throw(ArgumentError("finite-part reading implemented for -2 < Re(a) < 0"))
        # Integrate the local Taylor series analytically to avoid cancellation.
        t0 = min(0.1, 0.4 / max(1.0, abs(x), abs(y)))
        gc = _kdf_integrand_taylor(b0, ν, A, B, C, y, x, nseries)
        series_part = sum(gc[k + 1] * t0^(a + k) / (a + k) for k in 0:nseries)
        plain = integrate(t -> t^(a - 1) * g(t), t0, 1;
                               rtol=rtol, maxdepth=maxdepth, kwargs...)
        val = series_part + plain
    end
    return val / beta(a, b0)
end

# On-support formula on the normalized shell, followed by dilation to (a,b).
function _self_energy_closed_generic(d, s, a, b, r, p, q; atol=1e-15, rtol=1e-13, quad_rtol=1e-11, kwargs...)
    a < r < b || throw(ArgumentError("expected a < r < b"))
    α = a / b
    rr = r / b
    scale = b^(2 * (p + q) - 2s)
    λ = (d + 2s) / 2
    S1 = surface_area_sphere(d - 1)
    Lm = rr^2 - α^2
    Lp = 1 - rr^2
    X = Lm / rr^2
    Y = -Lm / Lp
    Z = -Lp / rr^2
    W = -Lp / Lm
    Greg = gamma(d / 2) * gamma(-1 - 2s) / (gamma(-s) * gamma((d - 2) / 2 - s))
    Gsing = gamma(d / 2) * gamma(1 + 2s) / (gamma(λ) * gamma(s + 1))
    kdf_left(aa, ν, A, B, e, C) = kdf_block(aa, ν, A, B, e, C, Y, X; atol=atol, rtol=rtol)
    kdf_right(aa, ν, A, B, e, C) =
        kdf_block_pfaff_appell(aa, ν, A, B, e, C, W, Z; atol=atol, rtol=rtol)
    f32_left(z) = _₃F₂(1, s + 2 - d / 2, s + 1, 2, 2s + 2, z)
    f32_right(z) = kdf_block_pfaff_appell(
        1, 0, s + 2 - d / 2, s + 1, 2, 2s + 2, 0, z;
        atol=atol, rtol=rtol)

    TLreg = S1 / 2 * Greg * rr^(-2 - 2s) * Lm^(p + 1) * Lp^q *
            (f32_left(X) -
             beta(1, p + 1) * kdf_left(1.0, -q, s + 2 - d / 2, s + 1, p + 2, 2s + 2))
    TLsing = S1 / 2 * Gsing * rr^(2s) * Lm^(p - 2s) * Lp^q *
             (beta(-2s, 1) * hyp2f1(-s, 1 - d / 2 - s, 1 - 2s, X) -
              beta(-2s, p + 1) * kdf_left(-2s, -q, -s, 1 - d / 2 - s, p + 1 - 2s, -2s))
    TRreg = S1 / 2 * Greg * rr^(-2 - 2s) * Lm^p * Lp^(q + 1) *
            (f32_right(Z) -
             beta(1, q + 1) * kdf_right(1.0, -p, s + 2 - d / 2, s + 1, q + 2, 2s + 2))
    TRsing = S1 / 2 * Gsing * rr^(2s) * Lm^p * Lp^(q - 2s) *
             (beta(-2s, 1) * hyp2f1(-s, 1 - d / 2 - s, 1 - 2s, Z) -
              beta(-2s, q + 1) * kdf_right(-2s, -p, -s, 1 - d / 2 - s, q + 1 - 2s, -2s))
    return scale * (TLreg + TLsing + TRreg + TRsing)
end

_is_removable_halforder(s) =
    s isa Real && s > 0 && abs(2s - round(2s)) <= 100eps(float(2s)) && isodd(Int(round(2s)))

# Cauchy mean of the generic form about a removable point s0 (a half-odd-integer
# order, or s0 = (p+1)/2, (q+1)/2).
function self_energy_closed_halfinteger_cauchy(d, s0, a, b, r, p, q; radius=1e-3,
                                               npoints=64, atol=1e-15, rtol=1e-13, kwargs...)
    total = 0.0 + 0.0im
    for k in 0:(npoints - 1)
        θ = 2π * k / npoints
        phase = cis(θ)
        s = s0 + radius * phase
        regularized = (s - s0) *
            _self_energy_closed_generic(d, s, a, b, r, p, q;
                                        atol=atol, rtol=rtol, kwargs...)
        total += regularized / phase
    end
    value = total / (npoints * radius)
    abs(imag(value)) <= 1e-6 * max(1.0, abs(real(value))) ||
        error("half-order Cauchy average has unresolved imaginary part $(imag(value))")
    return real(value)
end

self_energy_closed_half_cauchy(d, a, b, r, p, q; kwargs...) =
    self_energy_closed_halfinteger_cauchy(d, 0.5, a, b, r, p, q; kwargs...)

const _EULER_GAMMA = Float64(Base.MathConstants.eulergamma)

_dadd(x, y) = (x[1] + y[1], x[2] + y[2])
_dmul(x, y) = (x[1] * y[1], x[2] * y[1] + x[1] * y[2])
_ddiv(x, y) = (x[1] / y[1], (x[2] * y[1] - x[1] * y[2]) / y[1]^2)

function _half_h3(d, x; atol=1e-15, rtol=1e-14, maxterms=200_000)
    A = ((5 - d) / 2, 1.0)
    B = (3 / 2, 1.0)
    C = (3.0, 2.0)
    term = (1.0, 0.0)
    total = term
    for n in 0:(maxterms - 1)
        factor = _ddiv(_dmul((A[1] + n, A[2]), (B[1] + n, B[2])),
                       ((n + 2) * (C[1] + n), (n + 2) * C[2]))
        term = _dmul(term, (x * factor[1], x * factor[2]))
        total = _dadd(total, term)
        n > 8 && max(abs(term[1]), abs(term[2])) <=
            atol + rtol * max(abs(total[1]), abs(total[2])) && return total
    end
    error("half-order 3F2 value/derivative did not converge for x=$x")
end

function _half_kreg(d, τ, η, y, x; atol=1e-15, rtol=1e-14, maxterms=200_000)
    A = ((5 - d) / 2, 1.0)
    B = (3 / 2, 1.0)
    C = (3.0, 2.0)
    e = τ + 2
    coef = (1.0, 0.0)
    total = (0.0, 0.0)
    for n in 0:(maxterms - 1)
        inner = hyp2f1(1 + n, -η, e + n, y)
        term = (coef[1] * inner, coef[2] * inner)
        total = _dadd(total, term)
        n > 8 && max(abs(term[1]), abs(term[2])) <=
            atol + rtol * max(abs(total[1]), abs(total[2])) && return total
        factor = _ddiv(_dmul((A[1] + n, A[2]), (B[1] + n, B[2])),
                       ((e + n) * (C[1] + n), (e + n) * C[2]))
        coef = _dmul(coef, (x * factor[1], x * factor[2]))
    end
    error("half-order regular KdF value/derivative did not converge for (y,x)=($y,$x)")
end

function _half_hyp2f1_lower_dual(a, b, c, c1, z;
                                  atol=1e-15, rtol=1e-14, maxterms=200_000)
    term = (1.0, 0.0)
    total = term
    for m in 0:(maxterms - 1)
        numerator = (a + m) * (b + m)
        denominator = ((c + m) * (m + 1), c1 * (m + 1))
        factor = _ddiv((numerator, 0.0), denominator)
        term = _dmul(term, (z * factor[1], z * factor[2]))
        total = _dadd(total, term)
        m > 8 && max(abs(term[1]), abs(term[2])) <=
            atol + rtol * max(abs(total[1]), abs(total[2])) && return total
    end
    error("half-order transformed 2F1 value/derivative did not converge for z=$z")
end

function _half_ksing(d, τ, η, y, x; atol=1e-15, rtol=1e-14, maxterms=200_000)
    A = (-1 / 2, -1.0)
    B = ((1 - d) / 2, -1.0)
    e = (float(τ), -2.0)
    coef = (1.0, 0.0)
    total = (0.0, 0.0)
    z = y / (y - 1)
    pfaff = (1 - y)^η
    for n in 0:(maxterms - 1)
        inner = _half_hyp2f1_lower_dual(τ + 1, -η, e[1] + n, e[2], z;
                                        atol=atol, rtol=rtol, maxterms=maxterms)
        inner = (pfaff * inner[1], pfaff * inner[2])
        term = _dmul(coef, inner)
        total = _dadd(total, term)
        n > 8 && max(abs(term[1]), abs(term[2])) <=
            atol + rtol * max(abs(total[1]), abs(total[2])) && return total
        numerator = _dmul((A[1] + n, A[2]), (B[1] + n, B[2]))
        denominator = ((e[1] + n) * (n + 1), e[2] * (n + 1))
        factor = _ddiv(numerator, denominator)
        coef = _dmul(coef, (x * factor[1], x * factor[2]))
    end
    error("half-order singular KdF value/derivative did not converge for (y,x)=($y,$x)")
end

function _half_beta_gauss(d, x; atol=1e-15, rtol=1e-14, maxterms=200_000)
    a = (-1 / 2, -1.0)
    b = ((1 - d) / 2, -1.0)
    poch = (1.0, 0.0)
    factorial_part = 1.0
    harmonic = 0.0
    residue = 0.0
    finite = -1.0
    xpower = 1.0
    for n in 1:maxterms
        poch = _dmul(poch, (a[1] + n - 1, a[2]))
        poch = _dmul(poch, (b[1] + n - 1, b[2]))
        n == 1 ? (factorial_part = 1.0) :
                 (factorial_part *= (n - 1) * n)
        xpower *= x
        value = poch[1] / factorial_part
        derivative = poch[2] / factorial_part
        residue_term = value * xpower / 2
        finite_term = (derivative / 2 + value * (harmonic - 1)) * xpower
        residue += residue_term
        finite += finite_term
        n > 8 && max(abs(residue_term), abs(finite_term)) <=
            atol + rtol * max(abs(residue), abs(finite)) &&
            return residue, finite
        harmonic += 1 / n
    end
    error("half-order singular Gauss Laurent coefficients did not converge for x=$x")
end

function _half_branch(d, τ, η, gap, other, r, y, x;
                      atol=1e-15, rtol=1e-13, maxterms=200_000)
    abs(x) < 1 ||
        throw(ArgumentError("explicit half-order branch currently requires |x| < 1"))
    h3 = _half_h3(d, x; atol=atol, rtol=rtol, maxterms=maxterms)
    kr = _half_kreg(d, τ, η, y, x; atol=atol, rtol=rtol, maxterms=maxterms)
    br0 = h3[1] - kr[1] / (τ + 1)
    br1 = h3[2] - kr[2] / (τ + 1)

    gauss_residue, gauss_finite =
        _half_beta_gauss(d, x; atol=atol, rtol=rtol, maxterms=maxterms)
    ks = _half_ksing(d, τ, η, y, x; atol=atol, rtol=rtol, maxterms=maxterms)
    beta_residue = τ * ks[1] / 2
    beta_finite = τ * ks[2] / 2 +
                  τ * (_EULER_GAMMA - 1 + digamma(τ)) * ks[1]
    bs_residue = gauss_residue - beta_residue
    bs_finite = gauss_finite - beta_finite

    c = d / 2
    δ = (d - 3) / 2
    psi_minus_half = -_EULER_GAMMA - 2log(2) + 2
    # Regular connection coefficient Γ(d/2)Γ(-1-2s)/(Γ(-s)Γ((d-2)/2-s)) at s = 1/2 + h.
    # For d = 1, 3 the zero of 1/Γ((d-3)/2 - h) cancels the pole of Γ(-2-2h).
    if d == 3
        greg_residue = 0.0
        greg_finite = gamma(c) / (4gamma(-1 / 2))
    elseif d == 1
        greg_residue = 0.0
        greg_finite = -gamma(c) / (4gamma(-1 / 2))
    else
        psi_delta = digamma(δ)
        Q = gamma(c) / (gamma(-1 / 2) * gamma(δ))
        greg_residue = -Q / 4
        greg_finite = Q * ((3 / 2 - _EULER_GAMMA) / 2 -
                           (psi_minus_half + psi_delta) / 4)
    end
    gsing = gamma(c) / (gamma((d + 1) / 2) * gamma(3 / 2))
    gsing_logder = 2 * digamma(2.0) -
                   digamma((d + 1) / 2) -
                   digamma(3 / 2)

    regular_scale = r^(-3) * gap^(τ + 1) * other^η
    singular_scale = r * gap^(τ - 1) * other^η
    regular_finite = regular_scale *
        (greg_finite * br0 + greg_residue * (br1 - 2log(r) * br0))
    singular_finite = singular_scale * gsing *
        (bs_finite + (gsing_logder + 2log(r) - 2log(gap)) * bs_residue)
    residue = regular_scale * greg_residue * br0 +
              singular_scale * gsing * bs_residue
    sphere_factor = surface_area_sphere(d - 1) / 2
    return sphere_factor * (regular_finite + singular_finite), sphere_factor * residue
end

function self_energy_closed_half(d, a, b, r, p, q;
                                 atol=1e-15, rtol=1e-13, maxterms=200_000, kwargs...)
    a < r < b || throw(ArgumentError("expected a < r < b"))
    if iszero(p) || iszero(q)
        return self_energy_closed_half_cauchy(d, a, b, r, p, q;
                                              atol=atol, rtol=rtol, kwargs...)
    end
    α = a / b
    rr = r / b
    # The explicit half-order branches use the series in -(1-r^2)/r^2 directly; for
    # (r/b)^2 <= 1/2 fall back to the Cauchy mean of the generic closed form.
    rr^2 > 1 / 2 ||
        return self_energy_closed_half_cauchy(d, a, b, r, p, q; atol=atol, rtol=rtol, kwargs...)
    Lm = rr^2 - α^2
    Lp = 1 - rr^2
    left, left_residue =
        _half_branch(d, p, q, Lm, Lp, rr, -Lm / Lp, Lm / rr^2;
                     atol=atol, rtol=rtol, maxterms=maxterms)
    right, right_residue =
        _half_branch(d, q, p, Lp, Lm, rr, -Lp / Lm, -Lp / rr^2;
                     atol=atol, rtol=rtol, maxterms=maxterms)
    residue = left_residue + right_residue
    abs(residue) <= 2e-8 * max(1.0, abs(left), abs(right)) ||
        error("unresolved half-order left/right residue $residue")
    return b^(2 * (p + q) - 1) * (left + right)
end

# Removable degeneracies s = (p+1)/2, (q+1)/2: B(-2s, p+1) = 0 against a zero
# lower KdF parameter (Remark "Reading of the KdF terms").
_is_removable_pq(s, p, q) = s isa Real &&
    (abs(p + 1 - 2s) < 1e-8 || abs(q + 1 - 2s) < 1e-8)

function self_energy_closed(d, s, a, b, r, p, q; kwargs...)
    if s isa Real && abs(s - 0.5) <= 100eps(float(s))
        return self_energy_closed_half(d, a, b, r, p, q; kwargs...)
    elseif _is_removable_halforder(s) || _is_removable_pq(s, p, q)
        return self_energy_closed_halfinteger_cauchy(d, float(s), a, b, r, p, q; kwargs...)
    end
    return _self_energy_closed_generic(d, s, a, b, r, p, q; kwargs...)
end

# Local operator (-Δ)^m u(r) for u(x) = F(|x|^2), F(t) = (t-a^2)^p (b^2-t)^q, at an
# interior point a < r < b. Uses Δ[F(|x|^2)] = (L F)(|x|^2), L = 4t D^2 + 2d D, and
# tracks (-L)^m F as sum_j c_j(t) F^(j)(t) with polynomial coefficients c_j.
function local_power_laplacian(d, m::Integer, a, b, r, p, q)
    a < r < b || throw(ArgumentError("expected a < r < b"))
    pder(c) = length(c) == 1 ? [zero(eltype(c))] : [c[i + 1] * i for i in 1:(length(c) - 1)]
    function padd!(dict, j, c)
        old = get(dict, j, [0.0])
        n = max(length(old), length(c))
        dict[j] = [get(old, i, 0.0) + get(c, i, 0.0) for i in 1:n]
    end
    shift(c) = [0.0; c]                      # multiplication by t
    coeffs = Dict(0 => [1.0])
    for _ in 1:m
        next = Dict{Int,Vector{Float64}}()
        for (j, c) in coeffs
            c1 = pder(c)
            c2 = pder(c1)
            padd!(next, j, -(4 .* shift(c2) .+ [2d .* c1; 0.0][1:length(shift(c2))]))
            padd!(next, j + 1, -(8 .* shift(c1) .+ [2d .* c; 0.0][1:length(shift(c1))]))
            padd!(next, j + 2, -4 .* shift(c))
        end
        coeffs = next
    end
    t = r^2
    falling(x, k) = prod((x - i for i in 0:(k - 1)); init=1.0)
    Fder(j) = sum(binomial(j, i) * falling(p, i) * (t - a^2)^(p - i) *
                  (-1)^(j - i) * falling(q, j - i) * (b^2 - t)^(q - j + i) for i in 0:j)
    peval(c) = sum(c[i] * t^(i - 1) for i in eachindex(c))
    return sum(peval(c) * Fder(j) for (j, c) in coeffs)
end

_is_positive_integer_order(s) =
    s isa Real && s > 0 && abs(s - round(s)) <= 100eps(float(s))

# At a positive integer order the bracket [f(r)(W_in+W_out)+S] has a simple pole
# cancelled by the zero of the analytic constant; the product is the removable
# limit, the local operator (-Δ)^m u(r), computed as a Cauchy mean in s.
function _radial_action_closed_integer(d, m, a, b, r, p, q; radius=1e-3, npoints=64,
                                       kwargs...)
    fr = shell_profile(r, a, b, p, q)
    total = 0.0 + 0.0im
    for k in 0:(npoints - 1)
        s = m + radius * cis(2π * k / npoints)
        bracket = fr * (inner_tail_closed(d, s, a, r) + outer_tail_closed(d, s, b, r)) +
                  _self_energy_closed_generic(d, s, a, b, r, p, q; kwargs...)
        total += fractional_laplacian_constant(d, s) * bracket
    end
    value = total / npoints
    abs(imag(value)) <= 1e-6 * max(1.0, abs(real(value))) ||
        error("integer-order Cauchy average has unresolved imaginary part $(imag(value))")
    return real(value)
end

function radial_action_closed(d, s, a, b, r, p, q; include_constant=true, kwargs...)
    if _is_positive_integer_order(s)
        include_constant ||
            throw(ArgumentError("at a positive integer order only the product with the " *
                                "constant is finite; use include_constant=true"))
        return _radial_action_closed_integer(d, round(Int, s), a, b, r, p, q; kwargs...)
    end
    fr = shell_profile(r, a, b, p, q)
    tails = inner_tail_closed(d, s, a, r) + outer_tail_closed(d, s, b, r)
    self = self_energy_closed(d, s, a, b, r, p, q; kwargs...)
    value = fr * tails + self
    return include_constant ? fractional_laplacian_constant(d, s) * value : value
end

function radial_action_closed_half(d, a, b, r, p, q; include_constant=true, kwargs...)
    fr = shell_profile(r, a, b, p, q)
    tails = inner_tail_closed(d, 0.5, a, r) + outer_tail_closed(d, 0.5, b, r)
    self = self_energy_closed_half(d, a, b, r, p, q; kwargs...)
    value = fr * tails + self
    return include_constant ? fractional_laplacian_constant(d, 0.5) * value : value
end

# Richardson-extrapolated symmetric PV reference for s > 1/2.
function self_energy_pv_cutoff_logsub(d, s, a, b, r, p, q, δ; rtol=1e-10, maxdepth=34)
    0 < s < 1 || throw(ArgumentError(FINITE_PART_RANGE_MSG(s)))
    fr = shell_profile(r, a, b, p, q)
    G(ρ) = (fr - shell_profile(ρ, a, b, p, q)) * radial_kernel_closed(d, s, r, ρ) * ρ^(d - 1)
    left = integrate(z -> G(r - exp(z)) * exp(z), log(δ), log(r - a); rtol=rtol, maxdepth=maxdepth)
    right = integrate(z -> G(r + exp(z)) * exp(z), log(δ), log(b - r); rtol=rtol, maxdepth=maxdepth)
    return left + right
end

function _solve_lsq(M::Matrix{Float64}, v::Vector{Float64})
    nrow, n = size(M)
    A = zeros(n, n)
    y = zeros(n)
    for i in 1:n
        for j in 1:n
            A[i, j] = sum(M[k, i] * M[k, j] for k in 1:nrow)
        end
        y[i] = sum(M[k, i] * v[k] for k in 1:nrow)
    end
    for k in 1:n
        pivot = k
        for i in (k + 1):n
            abs(A[i, k]) > abs(A[pivot, k]) && (pivot = i)
        end
        if pivot != k
            A[[k, pivot], :] = A[[pivot, k], :]
            y[[k, pivot]] = y[[pivot, k]]
        end
        for i in (k + 1):n
            f = A[i, k] / A[k, k]
            A[i, k:n] .-= f .* A[k, k:n]
            y[i] -= f * y[k]
        end
    end
    x = zeros(n)
    for k in n:-1:1
        x[k] = (y[k] - sum(A[k, j] * x[j] for j in (k + 1):n; init=0.0)) / A[k, k]
    end
    return x
end

function self_energy_half_cutoff_logsub(d, a, b, r, p, q, δ; rtol=1e-11, maxdepth=36)
    fr = shell_profile(r, a, b, p, q)
    G(ρ) = (fr - shell_profile(ρ, a, b, p, q)) *
           radial_kernel_half_closed(d, r, ρ) * ρ^(d - 1)
    left = integrate(z -> G(r - exp(z)) * exp(z), log(δ), log(r - a);
                          rtol=rtol, maxdepth=maxdepth)
    right = integrate(z -> G(r + exp(z)) * exp(z), log(δ), log(b - r);
                           rtol=rtol, maxdepth=maxdepth)
    return left + right
end

function self_energy_half(d, a, b, r, p, q; nlevels=9,
                          delta0=min(r - a, b - r) / 8,
                          rtol=1e-11, maxdepth=36, kwargs...)
    a < r < b || throw(ArgumentError("expected a < r < b"))
    nlevels >= 6 || throw(ArgumentError("expected at least six cutoff levels"))
    deltas = [delta0 * 2.0^(-j) for j in 0:(nlevels - 1)]
    vals = [self_energy_half_cutoff_logsub(d, a, b, r, p, q, δ;
                                           rtol=rtol, maxdepth=maxdepth)
            for δ in deltas]
    M = hcat(ones(nlevels), deltas, deltas .^ 2, deltas .^ 3, deltas .^ 4)
    return _solve_lsq(M, vals)[1]
end

function radial_action_half(d, a, b, r, p, q; include_constant=true, kwargs...)
    fr = shell_profile(r, a, b, p, q)
    tails = inner_tail_closed(d, 0.5, a, r) + outer_tail_closed(d, 0.5, b, r)
    self = self_energy_half(d, a, b, r, p, q; kwargs...)
    value = fr * tails + self
    return include_constant ? fractional_laplacian_constant(d, 0.5) * value : value
end

function self_energy_pv_extrapolated(d, s, a, b, r, p, q; nlevels=8, delta0=min(r - a, b - r) / 8,
                                     rtol=1e-10, maxdepth=34)
    deltas = [delta0 * 2.0^(-j) for j in 0:(nlevels - 1)]
    vals = [self_energy_pv_cutoff_logsub(d, s, a, b, r, p, q, δ; rtol=rtol, maxdepth=maxdepth)
            for δ in deltas]
    e1 = 2 - 2s
    M = hcat(ones(nlevels), deltas .^ e1, deltas .^ (e1 + 1), deltas .^ 2, deltas .^ (e1 + 2))
    return _solve_lsq(M, vals)[1]
end

function radial_action_pv_extrapolated(d, s, a, b, r, p, q; include_constant=true, kwargs...)
    fr = shell_profile(r, a, b, p, q)
    tails = inner_tail_closed(d, s, a, r) + outer_tail_closed(d, s, b, r)
    self = self_energy_pv_extrapolated(d, s, a, b, r, p, q; kwargs...)
    value = fr * tails + self
    return include_constant ? fractional_laplacian_constant(d, s) * value : value
end

# Hole-region single-sum KdF formula.
# Appell F2 form of Proposition prop:hole, summed along the second index:
# inner Gauss factors 2F1(s + 1 + k, q + 1; p + q + 2; 1 - a^2/b^2) with argument in [0,1).
function hole_pf_closed(d, s, a, b, r, p, q; atol=1e-15, rtol=1e-14, maxterms=100_000)
    0 <= r < a || throw(ArgumentError("expected 0 <= r < a"))
    λ = (d + 2s) / 2
    y = 1 - a^2 / b^2
    prefactor = surface_area_sphere(d - 1) / 2 * (b^2 - a^2)^(p + q + 1) *
                b^(-2 - 2s) * beta(p + 1, q + 1)
    r == 0 && return prefactor * hyp2f1(s + 1, q + 1, p + q + 2, y)
    logξ = 2 * log(r / b)
    total = 0.0
    coef = 1.0
    for k in 0:(maxterms - 1)
        term = coef * _weighted_gauss(s + 1 + k, q + 1, p + q + 2, y, k * logξ)
        total += term
        if k > 5 && abs(term) <= atol + rtol * abs(total)
            return prefactor * total
        end
        coef *= (λ + k) * (s + 1 + k) / ((d / 2 + k) * (k + 1))
    end
    error("hole_pf_closed did not converge after $maxterms terms")
end

hole_pf_quad(d, s, a, b, r, p, q; kwargs...) =
    integrate(ρ -> shell_profile(ρ, a, b, p, q) *
                        radial_kernel_closed(d, s, r, ρ) * ρ^(d - 1), a, b; kwargs...)

hole_action_closed(d, s, a, b, r, p, q; include_constant=true, kwargs...) =
    (include_constant ? -fractional_laplacian_constant(d, s) : -1.0) *
    hole_pf_closed(d, s, a, b, r, p, q; kwargs...)

# Taylor coefficients g_k(r) of (1/2) K_{d,s}(r, sqrt t) (1-t)^q at t = 0 (t < r^2).
function hole_volume_coefficients(d, s, q, r, K::Integer)
    κ = π^(d / 2) / gamma(d / 2) * r^(-(d + 2s))
    β = [_hypergeom_coeff((d + 2s) / 2, s + 1, d / 2, m) for m in 0:K]
    qi = [pochhammer(-q, i) / factorial(big(i)) for i in 0:K]
    return [κ * sum(Float64(qi[i + 1]) * β[k - i + 1] * r^(-2(k - i)) for i in 0:k) for k in 0:K]
end

# Ball action on |x|^{2P}(1-|x|^2)^q at 0 < r < 1, continued in P below -d/2
# (Hadamard finite part at the origin). The diagonal uses the same regularised
# finite part as `self_energy_regularized`.
# At a pole P in -d/2 - N0 it throws, unless `regular_part=true`, in which case it
# returns the constant term of the Laurent expansion in P (Hadamard finite part with
# fp ∫_0^δ t^{-1} dt = log δ).
function ball_action_continued(d, s, P, q, r; K=24, include_constant=true,
                               regular_part=false, rtol=1e-10, maxdepth=30)
    0 < s < 1 || throw(ArgumentError(FINITE_PART_RANGE_MSG(s)))
    0 < r < 1 || throw(ArgumentError("expected 0 < r < 1"))
    μ0 = (d - 2) / 2
    resonant(k) = abs(P + μ0 + k + 1) < 1e-10
    !regular_part && any(resonant, 0:K) &&
        throw(ArgumentError("P = $P is a pole of the continued ball action"))
    fP(ρ) = ρ^(2P) * (1 - ρ^2)^q
    fr = fP(r)
    M(ρ) = radial_kernel_closed(d, s, r, ρ) * ρ^(d - 1)
    m = r / 2
    # f(r) ∫_0^m M  minus  fp ∫_0^{m^2} t^P ψ(t) dt, with ψ = t^{μ0} Σ g_k t^k near 0
    near_fr = fr * integrate(M, 0, m; rtol=1e-12)
    T = m^2
    t1 = T / 4
    g = hole_volume_coefficients(d, s, q, r, K)
    ψ(t) = (1 - t)^q * radial_kernel_closed(d, s, r, sqrt(t)) * t^μ0 / 2
    fp_near = integrate(t -> t^P * ψ(t), t1, T; rtol=1e-12) +
              sum(resonant(k) ? g[k + 1] * log(t1) :
                  g[k + 1] * t1^(P + μ0 + k + 1) / (P + μ0 + k + 1) for k in 0:K)
    pv = _regularized_diagonal_pv(d, s, m, r, 1.0, 0.0, P, q, 1.0; rtol=rtol)
    value = fr * outer_tail_closed(d, s, 1.0, r) + near_fr - fp_near + pv
    return include_constant ? fractional_laplacian_constant(d, s) * value : value
end

# Beta factor B(p+1, -p-mu-1), read by continuity for integer p.
function _moving_endpoint_beta(p, μ)
    if isinteger(p)
        return sum((-1)^j * binomial(Int(p), j) / (j - p - μ - 1) for j in 0:Int(p))
    end
    isinteger(μ) && μ >= 0 && return 0.0
    return gamma(p + 1) * gamma(-p - μ - 1) / gamma(-μ)
end

# Truncated small-hole expansion of the on-support action (Theorem: small-hole
# expansion). In the confluent case p ∉ N0, p + d/2 ∈ Z, the resonant orders
# n = p + d/2 + k use the regular part of the continued ball action and the
# logarithmic hole term g_k (-1)^n C(p,n) [ψ(n+1) - ψ(p+1-n) - log a^2] a^(2n).
function small_hole_expansion(d, s, a, r, p, q; N=3, include_constant=true, kwargs...)
    0 < a < r < 1 || throw(ArgumentError("expected 0 < a < r < 1"))
    confluent = !isinteger(p) && isinteger(p + d / 2)
    binom(n) = prod((p - i) / (i + 1) for i in 0:(n - 1); init=1.0)
    nmax = isinteger(p) ? min(N, Int(p)) : N
    total = sum((-1)^n * binom(n) * a^(2n) *
                ball_action_continued(d, s, p - n, q, r; include_constant=false,
                                      regular_part=confluent, kwargs...)
                for n in 0:nmax)
    kmax = max(0, ceil(Int, N + 1 - p - d / 2))
    g = hole_volume_coefficients(d, s, q, r, kmax)
    for k in 0:kmax
        p + d / 2 + k < N + 1 || continue
        if confluent
            n = Int(p + d / 2 + k)
            total -= g[k + 1] * (-1)^n * binom(n) *
                     (digamma(n + 1) - digamma(p + 1 - n) - log(a^2)) * a^(2n)
        else
            total -= g[k + 1] * _moving_endpoint_beta(p, (d - 2) / 2 + k) * a^(2p + d + 2k)
        end
    end
    return include_constant ? fractional_laplacian_constant(d, s) * total : total
end


# Reciprocal Gamma as an entire function (zero at the poles of Gamma).
_rgamma(x) = (x <= 0 && isinteger(x)) ? 0.0 : 1 / SpecialFunctions.gamma(x)

# Monomial coefficients a_h of P_{p,q,α}(z) = (z-α^2)^p (1-z)^q (eq:polynomialcoefficients).
function _polynomial_coefficients(p::Integer, q::Integer, a)
    [sum(binomial(p, i) * binomial(q, h - i) * (-a^2)^(p - i) * (-1)^(h - i)
         for i in max(0, h - q):min(p, h)) for h in 0:(p + q)]
end

# Jacobi connection coefficients C_k^{(R)} (eq:polynomialconnections), β = d/2 - 1.
function _polynomial_connections(d, p::Integer, q::Integer, a, R)
    β = d / 2 - 1
    ah = _polynomial_coefficients(p, q, a)
    [(2k + β + 1) * sum(ah[h + 1] * R^(2h) * binomial(h, k) * beta(β + h + 1, k + 1)
                        for h in k:(p + q)) for k in 0:(p + q)]
end

# Ball blocks B^in, B^out (eq:polynomialballinside/outside), entire in s.
_ball_block_in(d, s, k, t) = (-1)^k * 4.0^s * SpecialFunctions.gamma(d / 2 + k + s) /
    SpecialFunctions.gamma(d / 2) * _rgamma(k - s + 1) * hyp2f1(s - k, d / 2 + k + s, d / 2, t^2)
_ball_block_out(d, s, k, t) = (-1)^k * 4.0^s * SpecialFunctions.gamma(d / 2 + k + s) *
    _rgamma(-k - s) / SpecialFunctions.gamma(d / 2 + 2k + 1) * t^(-d - 2k - 2s) *
    hyp2f1(k + s + 1, d / 2 + k + s, d / 2 + 2k + 1, t^(-2))

# Theorem "Polynomial shell reduction": the action of (-Δ)^s, s > 0, on
# (|x|^2-a^2)^p (1-|x|^2)^q 1_{a<|x|<1} for p, q ∈ N0, as a difference of balls.
function polynomial_shell_action(d, s, a, r, p::Integer, q::Integer)
    s > 0 || throw(ArgumentError("expected s > 0"))
    0 < a < 1 || throw(ArgumentError("expected 0 < a < 1"))
    (r == a || r == 1) && return NaN
    C1 = _polynomial_connections(d, p, q, a, 1.0)
    Ca = _polynomial_connections(d, p, q, a, a)
    K = 0:(p + q)
    outer = r < 1 ? sum(C1[k + 1] * _ball_block_in(d, s, k, r) for k in K) :
                    sum(C1[k + 1] * _ball_block_out(d, s, k, r) for k in K)
    inner = r < a ? sum(Ca[k + 1] * _ball_block_in(d, s, k, r / a) for k in K) :
                    sum(Ca[k + 1] * _ball_block_out(d, s, k, r / a) for k in K)
    return outer - a^(-2s) * inner
end

end
