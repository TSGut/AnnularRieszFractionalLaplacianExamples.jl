# Part I. Check the exterior ball formula for the weight
# |x|^(2p) (1-|x|^2)_+^s and r > 1,
#   (-Δ)^s u(r) = -c_{d,s} |S^{d-1}|/2 r^(-d-2s) B(d/2+p, s+1)
#                 3F2(d/2+s, s+1, d/2+p; d/2, d/2+p+s+1; r^-2),
# written for p = 1 as a contiguous pair of 2F1 (as in polynomial_towers.jl).
# The reference is radial off-support quadrature of the shell weight with a
# hole of radius 1e-7, whose effect is O(1e-7^d).

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian: fractional_laplacian_constant, hyp2f1, surface_area_sphere
using SpecialFunctions: beta
using Printf

function ball_exterior_action(d, s, p, r)
    A = (d + 2s) / 2; B = s + 1; c = d / 2; z = r^(-2); e = c + p + s + 1
    h = p == 0 ? hyp2f1(A, B, e, z) :
        hyp2f1(A, B, e, z) + z * A * B / (c * e) * hyp2f1(A + 1, B + 1, e + 1, z)
    -fractional_laplacian_constant(d, s) * surface_area_sphere(d - 1) / 2 *
        r^(-(d + 2s)) * beta(c + p, s + 1) * h
end

worst = 0.0
for (d, s, p) in ((2, 0.3, 0), (2, 0.3, 1), (4, 0.7, 0), (6, 0.45, 1), (8, 0.6, 0)),
    r in (1.05, 1.5, 3.0)
    q = -fractional_laplacian_constant(d, s) *
        exterior_pf_quad(d, s, 1e-7, 1.0, r, p, s; rtol=1e-11, maxdepth=30)
    rel = abs(ball_exterior_action(d, s, p, r) - q) / abs(q)
    global worst = max(worst, rel)
    @printf("d=%d s=%.2f p=%d r=%.2f  relative difference %.2e\n", d, s, p, r, rel)
end
@printf("maximum relative difference %.2e\n", worst)
