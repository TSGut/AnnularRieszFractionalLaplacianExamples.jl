# Part II. Compare the closed form and quadrature in the hole, shell and exterior.

using AnnularRieszFractionalLaplacianExamples.Riesz

# Use four radii in the hole, nine in the shell and four outside the unit ball.
cases = [(2, 0.30, 0.50, -0.30, 0.30),
         (3, 0.35, 0.40, 0.70, 0.35),
         (4, 0.60, 0.60, 0.50, 0.40),
         (5, 0.75, 0.50, 0.70, 0.70)]
for (d, sigma, a, p, q) in cases
    radii = vcat(range(0.08, a - 0.04; length=4),
                 range(a + 0.04, 0.96; length=9),
                 range(1.08, 1.55; length=4))
    errors = map(radii) do r
        closed = riesz_potential_closed(d, sigma, a, 1.0, r, p, q; rtol=1e-14)
        direct = radial_potential_quad(d, sigma, a, 1.0, r, p, q; rtol=1e-12)
        relerr(closed, direct)
    end
    k = argmax(errors)
    println("d = $d, sigma = $sigma, p = $p, q = $q: max relative error ",
            errors[k], " at r = ", radii[k])
end

# The endpoint exponents p = q = -sigma of the figures in Part II, at alpha = 0.5,
# over the hole, the shell and the exterior (largest relative error per case).
for (d, sigma) in ((2, 0.3), (2, 0.7), (3, 0.35), (4, 0.6))
    radii = vcat(range(0.02, 0.48; length=12), range(0.52, 0.98; length=12),
                 range(1.02, 1.8; length=12))
    errors = [relerr(riesz_potential_closed(d, sigma, 0.5, 1.0, r, -sigma, -sigma;
                                            rtol=1e-14),
                     radial_potential_quad(d, sigma, 0.5, 1.0, r, -sigma, -sigma;
                                           rtol=1e-12)) for r in radii]
    k = argmax(errors)
    println("p = q = -sigma, d = $d, sigma = $sigma: max relative error ",
            errors[k], " at r = ", radii[k])
end
