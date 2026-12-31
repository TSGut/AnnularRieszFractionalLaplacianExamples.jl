using AnnularRieszFractionalLaplacianExamples.Riesz
using Test

@testset "radial Riesz kernel against angular quadrature" begin
    cases = ((2, 0.3, 1.4, 0.8),
             (3, 0.7, 0.7, 1.5),
             (4, 0.4, 1.3, 0.9),
             (5, 0.8, 0.9, 1.6))
    errors = [relerr(radial_kernel_closed(parameters...),
                     radial_kernel_quad(parameters...; rtol=1e-12))
              for parameters in cases]
    @test maximum(errors) < 2e-12
    @test isinf(radial_kernel_closed(2, 0.3, 0.8, 0.8))
    @test isfinite(radial_kernel_closed(2, 0.7, 0.8, 0.8))
end

@testset "near-boundary off-support series" begin
    parameters = (2, 0.3, 0.5, 1.0, 0.483878427, 0.0, 0.0)
    closed = riesz_potential_closed(parameters...)
    direct = radial_potential_quad(parameters...; rtol=2e-10)
    @test relerr(closed, direct) < 2e-7
end

@testset "three radial branches" begin
    cases = ((2, 0.3, 0.45, 1.0, 0.2, 0.4, 0.7),
             (3, 0.35, 0.45, 1.0, 0.72, 0.4, 0.7),
             (4, 0.7, 0.45, 1.0, 1.4, 0.4, 0.7),
             (5, 0.4, 0.3, 1.2, 0.8, -0.2, 0.5))
    for parameters in cases
        closed = riesz_potential_closed(parameters...)
        direct = radial_potential_quad(parameters...; rtol=2e-10)
        @test relerr(closed, direct) < 2e-7
    end
end

@testset "removable connection orders" begin
    cases = ((2, 0.5, 0.45, 1.0, 0.72, 0.4, 0.7),
             (3, 0.5, 0.5, 1.0, 0.72, 0.4, 0.7),
             (3, 1.0, 0.5, 1.0, 0.72, 0.4, 0.7))
    for parameters in cases
        closed = riesz_potential_closed(parameters...)
        direct = radial_potential_quad(parameters...; rtol=2e-10)
        @test relerr(closed, direct) < 2e-5
    end
end

@testset "Cauchy mean near the upper Riesz order" begin
    for d in 1:3
        sigma = d / 2 - 0.001
        closed = riesz_potential_closed(d, sigma, 0.5, 1.0, 0.8, 0.0, 0.0)
        reference = uniform_shell_potential(d, sigma, 0.5, 0.8)
        @test relerr(closed, reference) < 1e-9
    end
    @test_throws ArgumentError onsupport_potential_closed(2, 1.0, 0.5, 1.0, 0.8, 0.0, 0.0)
end

@testset "dilation" begin
    d, sigma, a, b, r, p, q = 3, 0.4, 0.8, 1.6, 1.1, 0.3, 0.6
    scaled = b^(2p + 2q + 2sigma) *
             riesz_potential_closed(d, sigma, a / b, 1.0, r / b, p, q)
    @test relerr(riesz_potential_closed(d, sigma, a, b, r, p, q), scaled) < 1e-11
end

@testset "solid-harmonic kernel" begin
    for ell in 0:3
        closed = radial_kernel_harmonic_closed(3, 0.4, ell, 1.4, 0.8)
        direct = radial_kernel_harmonic_quad(3, 0.4, ell, 1.4, 0.8)
        @test relerr(closed, direct) < 2e-9
    end
end

@testset "polynomial shell reduction (difference of balls)" begin
    # Finite Gauss sums of Theorem riesz:thm:rieszpolynomialshell against the
    # direct closed forms, in all three regions, including integer sigma.
    for (d, σ, a, p, q) in ((2, 0.3, 0.5, 1, 1), (3, 0.7, 0.4, 2, 0), (1, 0.2, 0.3, 0, 2),
                            (5, 1.0, 0.6, 1, 3), (3, 1.0, 0.5, 1, 2))
        for r in (0.3a, (a + 1) / 2, 1.4)
            @test relerr(polynomial_shell_potential(d, σ, a, r, p, q),
                         riesz_potential_closed(d, σ, a, 1.0, r, float(p), float(q))) < 1e-9
        end
    end
    # uniform shell corollary
    for r in (0.2, 0.75, 1.3)
        @test relerr(uniform_shell_potential(3, 0.4, 0.5, r),
                     radial_potential_quad(3, 0.4, 0.5, 1.0, r, 0.0, 0.0; rtol=1e-12)) < 1e-10
    end
end

@testset "reference quadrature near singular endpoints" begin
    # exact endpoint offsets: no mass lost for p, q close to -1 or small sigma
    for (d, σ, a, r, p, q) in ((3, 0.3, 0.5, 0.7, -0.95, 0.4), (2, 0.3, 0.5, 0.7, -0.8, -0.8),
                               (1, 0.1, 0.3, 0.6, 0.4, 0.6), (2, 0.3, 0.5, 0.4, -0.95, 0.2),
                               (3, 0.4, 0.5, 1.3, -0.9, -0.9))
        @test relerr(radial_potential_quad(d, σ, a, 1.0, r, p, q; rtol=1e-12),
                     riesz_potential_closed(d, σ, a, 1.0, r, p, q)) < 1e-9
    end
end
