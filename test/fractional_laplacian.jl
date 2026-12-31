using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
using Test

@testset "radial kernel" begin
    closed = radial_kernel_closed(2, 0.5, 2.0, 1.3)
    quad = radial_kernel_quad(2, 0.5, 2.0, 1.3; rtol=1e-11)
    @test relerr(closed, quad) < 1e-10

    closed = radial_kernel_closed(4, 0.75, 3.0, 1.1)
    quad = radial_kernel_quad(4, 0.75, 3.0, 1.1; rtol=1e-11)
    @test relerr(closed, quad) < 1e-10
end

@testset "one-dimensional shell" begin
    d, s, a, b, p, q = 1, 0.35, 0.5, 1.0, 0.4, 0.7
    r, ρ = 0.2, 0.75
    paired = abs(r - ρ)^(-1 - 2s) + (r + ρ)^(-1 - 2s)
    @test relerr(radial_kernel_closed(d, s, r, ρ), paired) < 1e-12

    profile(y) = (a < abs(y) < b) ?
        (y^2 - a^2)^p * (b^2 - y^2)^q : 0.0
    qk(lo, hi, r) = integrate(
        y -> profile(y) / abs(r - y)^(1 + 2s), lo, hi; rtol=1e-11)
    for r in (0.0, 0.2)
        direct = -fractional_laplacian_constant(d, s) *
                 (qk(-b, -a, r) + qk(a, b, r))
        closed = hole_action_closed(d, s, a, b, r, p, q)
        @test relerr(closed, direct) < 1e-9
    end
end

@testset "nondegenerate half-order kernel" begin
    for (d, r, ρ) in ((2, 1.3, 0.7), (3, 0.8, 0.65),
                      (4, 1.4, 1.1), (5, 0.9, 0.4))
        half = radial_kernel_half_closed(d, r, ρ)
        closed = radial_kernel_closed(d, 0.5, r, ρ)
        quad = radial_kernel_quad(d, 0.5, r, ρ; rtol=1e-11)
        @test relerr(half, closed) < 1e-11
        @test relerr(half, quad) < 1e-10
    end
end

@testset "kernel connection form" begin
    # eq. connform equals the closed kernel and the quadrature, both sides of s=1/2
    for (d, s, r, ρ) in [(2, 0.3, 1.5, 1.2), (3, 0.7, 2.0, 1.3), (4, 0.6, 3.0, 1.7)]
        cf = radial_kernel_connform(d, s, r, ρ)
        closed = radial_kernel_closed(d, s, r, ρ)
        @test relerr(cf, closed) < 1e-11
    end
end

@testset "solid-harmonic kernel" begin
    # eq. kernell vs Funk-Hecke quadrature, d=2 (Chebyshev limit) to d=5, l=0..3
    for (d, s, r, ρ) in [(2, 0.3, 1.5, 1.1), (3, 0.4, 2.0, 1.2), (5, 0.25, 2.0, 0.8)]
        for l in (0, 1, 2, 3)
            closed = radial_kernel_harmonic_closed(d, s, l, r, ρ)
            quad = radial_kernel_harmonic_quad(d, s, l, r, ρ; rtol=1e-11, maxdepth=34)
            @test relerr(closed, quad) < 1e-8
        end
    end
    # l=0 reduces to the plain radial kernel
    @test relerr(radial_kernel_harmonic_closed(3, 0.5, 0, 2.0, 1.0),
                 radial_kernel_closed(3, 0.5, 2.0, 1.0)) < 1e-12
end

@testset "solid-harmonic action reduction (d=3, l=1)" begin
    # Funk-Hecke reduction vs direct 3D principal-value quadrature at the pole x=r e3,
    # Y_1 = cosθ so Y_1(x-hat)=1 there. Compare at fixed symmetric cutoff δ.
    d, s, a, b, r = 3, 0.6, 1.0, 2.0, 1.4
    p = q = s
    f(ρ) = (a < ρ < b) ? (ρ^2 - a^2)^p * (b^2 - ρ^2)^q : 0.0
    λ = (d + 2s) / 2
    c = fractional_laplacian_constant(d, s)
    Itheta(ρ) = FractionalLaplacian.integrate(
        θ -> (f(r) - f(ρ) * cos(θ)) * sin(θ) / (r^2 + ρ^2 - 2r * ρ * cos(θ))^λ,
        0.0, π; rtol=1e-10, maxdepth=40)
    δ, Rmax = 5e-3, 200.0
    qk(g, lo, hi) = FractionalLaplacian.integrate(g, lo, hi; rtol=1e-9)
    direct = c * 2π * (qk(ρ -> Itheta(ρ) * ρ^2, 1e-6, r - δ) +
                       qk(ρ -> Itheta(ρ) * ρ^2, r + δ, b) +
                       qk(ρ -> Itheta(ρ) * ρ^2, b, Rmax))
    K0(ρ) = radial_kernel_closed(d, s, r, ρ)
    K1(ρ) = radial_kernel_harmonic_closed(d, s, 1, r, ρ)
    reduction = c * (qk(ρ -> (f(r) * K0(ρ) - f(ρ) * K1(ρ)) * ρ^2, a, r - δ) +
                     qk(ρ -> (f(r) * K0(ρ) - f(ρ) * K1(ρ)) * ρ^2, r + δ, b) +
                     f(r) * (qk(ρ -> K0(ρ) * ρ^2, 1e-6, a) + qk(ρ -> K0(ρ) * ρ^2, b, Rmax)))
    @test relerr(direct, reduction) < 1e-8
end

@testset "Kelvin covariance (radial functional equation)" begin
    # (-Δ)^s u(r) = r^{-d-2s} (-Δ)^s u*(1/r), u*(x)=|x|^{2s-d} u(x*),
    # f*(R)=R^{2s-d} f(1/R) on (1/b,1/a). Analytic hole/exterior tails + PV cutoff.
    function action_gen(d, s, fprof, lo, hi, r; δ=1e-3)
        c = fractional_laplacian_constant(d, s)
        fr = fprof(r)
        ig(ρ) = (fr - fprof(ρ)) * radial_kernel_closed(d, s, r, ρ) * ρ^(d - 1)
        qk(g, a, b) = FractionalLaplacian.integrate(g, a, b; rtol=1e-11)
        self = qk(ig, lo, r - δ) + qk(ig, r + δ, hi)
        c * (self + fr * (inner_tail_closed(d, s, lo, r) + outer_tail_closed(d, s, hi, r)))
    end
    for (d, s, a, b) in [(2, 0.3, 1.0, 1.7), (3, 0.35, 0.8, 1.5)]
        p = q = s
        f(ρ) = (a < ρ < b) ? (ρ^2 - a^2)^p * (b^2 - ρ^2)^q : 0.0
        fstar(R) = (1 / b < R < 1 / a) ? R^(2s - d) * f(1 / R) : 0.0
        for r in (1.1a, 0.9b)
            lhs = action_gen(d, s, f, a, b, r)
            rhs = r^(-d - 2s) * action_gen(d, s, fstar, 1 / b, 1 / a, 1 / r)
            @test relerr(lhs, rhs) < 5e-4   # cutoff-limited
        end
    end
end

@testset "boundary tails" begin
    closed = inner_tail_closed(2, 0.5, 1.0, 1.5)
    quad = inner_tail_quad(2, 0.5, 1.0, 1.5; rtol=1e-11)
    @test relerr(closed, quad) < 1e-10

    closed = outer_tail_closed(2, 0.5, 2.0, 1.5)
    quad = outer_tail_quad(2, 0.5, 2.0, 1.5; rtol=1e-11)
    @test relerr(closed, quad) < 1e-10
end

@testset "uniform shell" begin
    d, s, a, b = 3, 0.4, 0.45, 1.0
    constant = fractional_laplacian_constant(d, s)

    r = 0.3
    quad = -constant *
           (outer_tail_quad(d, s, a, r; rtol=1e-11) -
            outer_tail_quad(d, s, b, r; rtol=1e-11))
    @test relerr(uniform_shell_action(d, s, a, b, r), quad) < 1e-9

    r = 0.7
    quad = constant *
           (inner_tail_quad(d, s, a, r; rtol=1e-11) +
            outer_tail_quad(d, s, b, r; rtol=1e-11))
    @test relerr(uniform_shell_action(d, s, a, b, r), quad) < 1e-9

    r = 1.3
    quad = -constant *
           (inner_tail_quad(d, s, b, r; rtol=1e-11) -
            inner_tail_quad(d, s, a, r; rtol=1e-11))
    @test relerr(uniform_shell_action(d, s, a, b, r), quad) < 1e-9

    @test isnan(uniform_shell_action(d, s, a, b, a))
    @test isnan(uniform_shell_action(d, s, a, b, b))
end

@testset "two-endpoint Appell block" begin
    a, b, r = 1.0, 1.2, 2.0
    p = q = 0.5
    γ, σ = 0.4, 1.1
    closed = two_endpoint_block_closed(a, b, r, p, q, γ, σ)
    quad = two_endpoint_block_quad(a, b, r, p, q, γ, σ; rtol=1e-11)
    @test relerr(closed, quad) < 1e-9
end

@testset "exterior self-energy series" begin
    for (p, q) in ((0.5, 0.5), (0.0, 0.5), (0.5, 0.0))
        closed = exterior_pf_closed(2, 0.5, 1.0, 1.4, 2.5, p, q; rtol=1e-12)
        quad = exterior_pf_quad(2, 0.5, 1.0, 1.4, 2.5, p, q; rtol=1e-11)
        @test relerr(closed, quad) < 1e-9
        stable = exterior_pf_stable(2, 0.5, 1.0, 1.4, 2.5, p, q; rtol=1e-12)
        @test relerr(stable, quad) < 1e-9
    end

    # stable evaluator handles odd d with |y| > 1, where the naive series overflows
    for (d, s, a, b, r) in [(3, 0.4, 2 / 3, 1.5, 2.1), (5, 0.3, 0.556, 1.8, 2.52)]
        stable = exterior_pf_stable(d, s, a, b, r, s, s; rtol=1e-12)
        quad = exterior_pf_quad(d, s, a, b, r, s, s; rtol=1e-11)
        @test relerr(stable, quad) < 1e-8
    end
end

@testset "ball-limit block" begin
    b, r = 1.0, 2.0
    p, q, γ, σ = 0.5, 0.5, 0.6, 1.4
    closed = ball_limit_block_closed(b, r, p, q, γ, σ)
    quad = ball_limit_block_quad(b, r, p, q, γ, σ; rtol=1e-11)
    @test relerr(closed, quad) < 1e-10
end

@testset "on-support PV cutoff convergence" begin
    d, s = 2, 0.3
    a, b, r = 1.0, 2.0, 1.5
    p = q = s
    values = [
        radial_action_pv_cutoff(d, s, a, b, r, p, q, δ; rtol=1e-8, maxdepth=26)
        for δ in (0.01, 0.005, 0.0025)
    ]
    @test abs(values[3] - values[2]) < abs(values[2] - values[1])
    @test relerr(values[3], values[2]) < 2e-4
end

@testset "regularized on-support finite part" begin
    d, s = 2, 0.3
    a, b, r = 1.0, 2.0, 1.5
    p = q = s
    regularized = radial_action_regularized(d, s, a, b, r, p, q; rtol=1e-8, maxdepth=28)
    cutoff = radial_action_pv_cutoff(d, s, a, b, r, p, q, 0.000625; rtol=1e-8, maxdepth=28)
    @test abs(regularized - cutoff) < 2e-5

    d, s = 3, 0.25
    a, b, r = 0.7, 2.0, 0.95
    p, q = 0.4, 0.6
    regularized = radial_action_regularized(d, s, a, b, r, p, q; rtol=1e-7, maxdepth=26)
    cutoff = radial_action_pv_cutoff(d, s, a, b, r, p, q, 0.0003125; rtol=1e-7, maxdepth=26)
    @test abs(regularized - cutoff) < 3e-6

    # The second-order regularisation is accurate on all of (0,1), including s >= 1/2,
    # where the first-order integrands are unbounded: compare with the closed form.
    for (d, s, a, r, p, q) in ((1, 0.3, 0.3, 0.6, 0.3, 0.4), (1, 0.5, 0.3, 0.8, 0.3, 0.4),
                               (2, 0.5, 0.3, 0.6, 0.3, 0.4), (3, 0.5, 0.2, 0.5, 0.7, 0.5),
                               (2, 0.7, 0.5, 0.6, 0.3, 0.7), (2, 0.9, 0.5, 0.75, 0.3, 0.7),
                               (4, 0.95, 0.3, 0.75, 1.2, 0.4), (2, 0.5, 0.5, 0.75, 0.3, 0.7),
                               (2, 0.05, 0.5, 0.6, 0.3, 0.3))
        @test relerr(radial_action_regularized(d, s, a, 1.0, r, p, q),
                     radial_action_closed(d, s, a, 1.0, r, p, q)) < 1e-10
    end
end

@testset "hole-region closed form" begin
    # single-sum KdF formula vs direct quadrature, including odd d where the
    # inner Gauss functions are evaluated on the Pfaff-mapped branch
    for (d, s, a, b, r, p, q) in [(2, 0.3, 0.5, 1.0, 0.3, 0.3, 0.3),
                                  (2, 0.3, 0.5, 1.0, 0.3, 0.0, 0.3),
                                  (2, 0.3, 0.5, 1.0, 0.3, 0.3, 0.0),
                                  (3, 0.7, 0.6, 1.0, 0.45, 0.5, 0.8),
                                  (5, 0.25, 0.4, 1.0, 0.35, 1.1, 0.4)]
        closed = hole_pf_closed(d, s, a, b, r, p, q)
        quad = hole_pf_quad(d, s, a, b, r, p, q; rtol=1e-11)
        @test relerr(closed, quad) < 1e-9
    end
end

@testset "KdF block: resummation vs finite-part integral" begin
    # regular (a=1) and singular (a=-2s) blocks on the overlap domain
    k1 = kdf_block(1.0, -0.4, 0.85, 1.3, 2.35, 2.6, -0.7, 0.55)
    k2 = kdf_block_integral(1.0, -0.4, 0.85, 1.3, 2.35, 2.6, -0.7, 0.55; rtol=1e-12)
    @test relerr(k1, k2) < 1e-9
    k1 = kdf_block(-0.6, -0.4, -0.3, -0.3, 0.75, -0.6, -0.7, 0.55)
    k2 = kdf_block_integral(-0.6, -0.4, -0.3, -0.3, 0.75, -0.6, -0.7, 0.55; rtol=1e-12)
    @test relerr(k1, k2) < 1e-9
end

@testset "KdF block: Pfaff-Appell continuation" begin
    # One regular and one meromorphically continued singular KdF block with
    # x < -1. The transformed series has arguments xp,yp in (0,1).
    for parameters in ((1.0, -0.4, 0.8, 1.3, 2.2, 2.6, -2.0, -1.5),
                       (-0.6, -0.4, -0.3, -0.7, 0.75, -0.6, -2.0, -1.5))
        continued = kdf_block_pfaff_appell(parameters...)
        reference = kdf_block_integral(parameters...; rtol=1e-11, maxdepth=30)
        @test relerr(continued, reference) < 1e-9
    end
end

@testset "on-support closed form (radial theorem), s < 1/2" begin
    # against the regularized finite-part evaluator
    for (d, s, a, b, r, p, q) in [(2, 0.3, 0.5, 1.0, 0.75, 0.3, 0.3),
                                  (2, 0.3, 0.5, 1.0, 0.8, 0.0, 0.3),
                                  (2, 0.3, 0.5, 1.0, 0.8, 0.3, 0.0),
                                  (3, 0.4, 0.4, 1.0, 0.8, 0.7, 0.35),
                                  (4, 0.25, 0.6, 1.0, 0.85, 0.5, 0.4),
                                  (2, 0.3, 1.0, 2.0, 1.5, 0.3, 0.3)]
        closed = radial_action_closed(d, s, a, b, r, p, q)
        reg = radial_action_regularized(d, s, a, b, r, p, q; rtol=1e-9, maxdepth=30)
        @test relerr(closed, reg) < 1e-6
    end
    # r^2 <= b^2/2: right-branch blocks on the finite-part integral reading
    closed = radial_action_closed(2, 0.3, 0.2, 1.0, 0.5, 0.3, 0.3)
    reg = radial_action_regularized(2, 0.3, 0.2, 1.0, 0.5, 0.3, 0.3; rtol=1e-9, maxdepth=30)
    @test relerr(closed, reg) < 1e-6
end

@testset "on-support closed form near the inner circle (Euler integral fallback)" begin
    # Here the Pfaff-Appell series is slow; the right blocks switch to the Euler
    # integral form with a warning.
    @test FractionalLaplacian._pfaff_appell_slow(0.91, 0.948)
    @test !FractionalLaplacian._pfaff_appell_slow(0.75, 0.974)
    for (d, s, a, r) in ((2, 0.3, 0.2, 0.21), (2, 0.3, 0.05, 0.15), (2, 0.3, 0.5, 0.501))
        closed = @test_logs (:warn, r"Euler integral form") match_mode=:any radial_action_closed(
            d, s, a, 1.0, r, 0.3, 0.3)
        reg = radial_action_regularized(d, s, a, 1.0, r, 0.3, 0.3)
        @test relerr(closed, reg) < 1e-10
    end

    # The Cauchy mean passes complex orders through the Euler fallback at
    # s = 1/2 and at the removable lower parameter p + 1 - 2s = 0.
    a, r = 0.2, 0.32
    for (d, s, p, q) in ((1, 0.5, 0.0, 0.0), (2, 0.7, 0.4, 0.6))
        closed = @test_logs (:warn, r"Euler integral form") match_mode=:any radial_action_closed(
            d, s, a, 1.0, r, p, q)
        reg = radial_action_regularized(d, s, a, 1.0, r, p, q)
        @test relerr(closed, reg) < 1e-10
    end
end

@testset "on-support closed form, s > 1/2 (PV extrapolation reference)" begin
    d, s, a, b, r, p, q = 2, 0.7, 0.5, 1.0, 0.8, 0.7, 0.7
    closed = self_energy_closed(d, s, a, b, r, p, q)
    ref = self_energy_pv_extrapolated(d, s, a, b, r, p, q; nlevels=7, rtol=1e-9)
    @test relerr(closed, ref) < 1e-6
    # the same reference machinery reproduces the s < 1/2 regularized value
    d, s, p, q, r = 2, 0.3, 0.3, 0.3, 0.75
    ref = self_energy_pv_extrapolated(d, s, a, b, r, p, q; nlevels=7, rtol=1e-9)
    reg = self_energy_regularized(d, s, a, b, r, p, q; rtol=1e-9, maxdepth=30)
    @test relerr(ref, reg) < 1e-7
end

@testset "on-support half-order evaluator" begin
    cases = ((2, 0.5, 1.0, 0.8, 0.3, 0.3, 2.045816690476476),
             (4, 0.6, 1.0, 0.85, 0.5, 0.4, 2.002795452114490))
    for (d, a, b, r, p, q, reference) in cases
        half = radial_action_half(d, a, b, r, p, q; nlevels=9, rtol=1e-11)
        closedhalf = radial_action_closed_half(d, a, b, r, p, q)
        cauchyself = self_energy_closed_half_cauchy(d, a, b, r, p, q)
        fr = shell_profile(r, a, b, p, q)
        tails = inner_tail_closed(d, 0.5, a, r) + outer_tail_closed(d, 0.5, b, r)
        cauchyhalf = fractional_laplacian_constant(d, 0.5) * (fr * tails + cauchyself)
        dispatched = radial_action_closed(d, 0.5, a, b, r, p, q)
        @test relerr(half, reference) < 5e-9
        @test relerr(closedhalf, reference) < 5e-10
        @test relerr(closedhalf, cauchyhalf) < 5e-10
        @test relerr(dispatched, closedhalf) < 1e-12
    end
    for (d, a, b, r, p, q) in
        ((3, 0.4, 1.0, 0.8, 0.7, 0.35),
         (5, 0.55, 1.0, 0.8, 0.9, 0.55))
        explicit = self_energy_closed_half(d, a, b, r, p, q)
        cauchy = self_energy_closed_half_cauchy(d, a, b, r, p, q)
        @test relerr(explicit, cauchy) < 1e-8
    end
    d, a, b, r = 2, 0.5, 1.0, 0.8
    for (p, q) in ((0.0, 0.5), (0.5, 0.0))
        closed = radial_action_closed(d, 0.5, a, b, r, p, q)
        reference = radial_action_half(d, a, b, r, p, q; nlevels=9, rtol=1e-11)
        @test relerr(closed, reference) < 5e-9
    end
    @test relerr(radial_action_closed(d, 0.5, a, b, r, 0.0, 0.0),
                 uniform_shell_action(d, 0.5, a, b, r)) < 1e-10
end

@testset "higher-order continuation (s > 1)" begin
    d, a, b, r, p, q = 2, 0.5, 1.0, 0.8, 0.3, 0.7
    # noninteger s > 1: closed form vs high-precision mpmath reference (extras/)
    for (s, ref) in ((1.3, 15.232746559), (1.7, -14.7341267399),
                     (2.3, -1566.18352197), (2.7, 2130.215069))
        @test relerr(radial_action_closed(d, s, a, b, r, p, q), ref) < 1e-8
    end
    # removable half-odd-integer orders (Cauchy averaging) lie on the continuous curve:
    # compare against the two-sided neighbour mean (accurate to O(δ²))
    for s0 in (1.5, 2.5)
        δ = 1e-3
        mid = (radial_action_closed(d, s0 - δ, a, b, r, p, q) +
               radial_action_closed(d, s0 + δ, a, b, r, p, q)) / 2
        @test relerr(radial_action_closed(d, s0, a, b, r, p, q), mid) < 1e-4
    end
    # At positive integer orders the removable limit equals the local operator.
    # For d=2, a=1/2, r=4/5 and u(r)=((r^2-a^2)(1-r^2))^3, Delta^2 u=68.268096.
    @test relerr(local_power_laplacian(2, 2, 0.5, 1.0, 0.8, 3.0, 3.0), 68.268096) < 1e-13
    for (d, a, r, p, q) in ((2, 0.5, 0.8, 3.0, 3.0), (2, 0.5, 0.8, 0.3, 0.7),
                            (3, 0.4, 0.7, 2.5, 1.5), (5, 0.3, 0.6, 1.2, 0.4))
        for m in 1:3
            @test relerr(radial_action_closed(d, float(m), a, 1.0, r, p, q),
                         local_power_laplacian(d, m, a, 1.0, r, p, q)) < 1e-12
        end
    end
    @test_throws ArgumentError radial_action_closed(2, 2.0, 0.5, 1.0, 0.8, 3.0, 3.0;
                                                    include_constant=false)
end

@testset "continued ball action (small-hole reference)" begin
    # integrable exponent: agrees with the regularized evaluator at a = 0
    B1 = ball_action_continued(2, 0.3, 0.3, 0.3, 0.7; include_constant=false)
    B2 = radial_action_regularized(2, 0.3, 0.0, 1.0, 0.7, 0.3, 0.3;
                                   include_constant=false, rtol=1e-9, maxdepth=28)
    @test relerr(B1, B2) < 1e-6
end

@testset "small-hole expansion of the full action" begin
    # Full on-support action against the truncated expansion: even d (binomial only),
    # odd d (hole-volume family alpha^(2p+d+2k)), p != q, p > 1, integer p, and the
    # confluent case p + d/2 in Z (logarithmic terms).
    us = [0.032, 0.016, 0.008, 0.004, 0.002]
    for (d, s, p, q, r, N) in ((2, 0.3, 0.3, 0.3, 0.7, 3), (3, 0.3, 0.3, 0.3, 0.7, 3),
                               (4, 0.3, 0.3, 0.3, 0.7, 3), (3, 0.25, 1.4, 0.5, 0.6, 3),
                               (2, 0.3, 1.0, 0.3, 0.7, 3), (4, 0.3, 0.0, 0.3, 0.7, 3),
                               (3, 0.3, 0.5, 0.3, 0.7, 3), (1, 0.3, 0.3, 0.3, 0.7, 3),
                               (1, 0.3, 0.5, 0.3, 0.7, 3))
        diffs = map(us) do u
            a = r * sqrt(u)
            full = radial_action_regularized(d, s, a, 1.0, r, p, q;
                                             include_constant=false, rtol=1e-10, maxdepth=32)
            full - small_hole_expansion(d, s, a, r, p, q; N, include_constant=false)
        end
        scale = abs(small_hole_expansion(d, s, r * sqrt(us[end]), r, p, q; N,
                                         include_constant=false))
        # truncation error O(u^4) (O(u^4 log u) in the confluent case) plus a
        # ~1e-11 relative quadrature offset
        @test maximum(abs.(diffs)) < 1e-6 * scale
        @test maximum(abs.(diffs[2:end])) < 5e-8 * scale
    end
end

@testset "diagonal finite-part constants" begin
    @test singular_finite_part_A(0.5, 1.0, 2.0, 1.4) ≈ log(0.6 / 0.4)

    for (d, s, r) in ((2, 0.3, 1.5), (3, 0.7, 1.8), (4, 0.25, 1.2))
        C = diagonal_singularity_constant(d, s)
        D = C * (d - 1) / (2r)
        h = 1e-4
        Mleft = radial_kernel_closed(d, s, r, r - h) * (r - h)^(d - 1)
        Mright = radial_kernel_closed(d, s, r, r + h) * (r + h)^(d - 1)
        left = Mleft * h^(1 + 2s)
        right = Mright * h^(1 + 2s)
        @test relerr(left, C) < 2e-3
        @test relerr(right, C) < 2e-3
        Dleft = -(Mleft - C * h^(-1 - 2s)) * h^(2s)
        Dright = (Mright - C * h^(-1 - 2s)) * h^(2s)
        @test relerr(Dleft, D) < 2e-2
        @test relerr(Dright, D) < 2e-2
    end
end

@testset "polynomial shell reduction (difference of balls)" begin
    # Finite Gauss sums of Theorem thm:polynomialshell against independent evaluators
    # in all three regions, and against the continued closed form for s > 1.
    for (d, s, a, p, q) in ((2, 0.3, 0.5, 1, 1), (3, 0.7, 0.4, 2, 0), (1, 0.4, 0.3, 0, 2),
                            (5, 0.25, 0.6, 1, 3))
        for r in (0.3a, (a + 1) / 2, 1.4)
            ref = r < a ? -fractional_laplacian_constant(d, s) * hole_pf_quad(d, s, a, 1.0, r, p, q) :
                  r > 1 ? -fractional_laplacian_constant(d, s) * exterior_pf_quad(d, s, a, 1.0, r, p, q) :
                  radial_action_regularized(d, s, a, 1.0, r, p, q)
            @test relerr(polynomial_shell_action(d, s, a, r, p, q), ref) < 1e-10
        end
    end
    for s in (1.0, 1.4, 2.0, 2.3)
        @test relerr(polynomial_shell_action(2, s, 0.5, 0.75, 2, 1),
                     radial_action_closed(2, s, 0.5, 1.0, 0.75, 2.0, 1.0)) < 1e-11
    end
    # uniform shell corollary
    for r in (0.2, 0.75, 1.3)
        @test relerr(polynomial_shell_action(3, 0.4, 0.5, r, 0, 0),
                     uniform_shell_action(3, 0.4, 0.5, 1.0, r)) < 1e-12
    end
end

@testset "robustness: hole series near r = a, removable s = (p+1)/2" begin
    # large-b inner Gauss factors (previously failed in the library routine)
    for r in (0.45, 0.49, 0.4975)
        @test relerr(hole_pf_closed(6, 0.8, 0.5, 1.0, r, 1.5, 0.3),
                     hole_pf_quad(6, 0.8, 0.5, 1.0, r, 1.5, 0.3)) < 1e-10
    end
    # exterior Euler-integral series just outside the shell (previously overflowed)
    @test relerr(exterior_pf_stable(5, 0.8, 0.5, 1.0, 1.01, 1.5, 0.3),
                 exterior_pf_quad(5, 0.8, 0.5, 1.0, 1.01, 1.5, 0.3)) < 1e-9
    # removable degeneracies of the on-support closed form
    for (d, s, a, r, p, q) in ((2, 0.75, 0.5, 0.7, 0.5, 0.3), (3, 0.95, 0.4, 0.6, 0.3, 0.9))
        @test relerr(radial_action_closed(d, s, a, 1.0, r, p, q),
                     radial_action_regularized(d, s, a, 1.0, r, p, q)) < 1e-10
    end
end
