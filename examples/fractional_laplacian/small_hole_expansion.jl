# Table 1. Small-hole expansion (Theorem "Small-hole expansion" in the paper).
#
# Compares the full on-support action of the shell weight
# (|x|^2 - a^2)^p (1 - |x|^2)^q on a < |x| < 1 with the truncated expansion
#   sum_{n<=N} (-1)^n binom(p,n) a^(2n) R_{d,s,0,p-n,q}(r)
#   - c_{d,s} sum_k g_k(r) B(p+1, -p-d/2-k) a^(2p+d+2k)
# (with logarithmic terms in the confluent case p + d/2 in Z, p not in N0), and
# reports, for N = 0,...,3, the relative residual and the decay exponent in
# u = (a/r)^2 fitted from the two largest u. Fits with either residual below
# 1e-11 are flagged as near the numerical floor (about 1e-13).
# For the confluent case it also fits the coefficient of u^n log u in the
# order-(n-1) residual and compares it with the predicted value.
# Results are written to output/small_hole_expansion.csv.

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian: fractional_laplacian_constant
using Printf

outdir = joinpath(@__DIR__, "output")
mkpath(outdir)

cases = [(d=2, s=0.3, p=0.3, q=0.3, r=0.7),
         (d=3, s=0.3, p=0.3, q=0.3, r=0.7),
         (d=4, s=0.3, p=0.3, q=0.3, r=0.7),
         (d=3, s=0.25, p=1.4, q=0.5, r=0.6),
         (d=5, s=0.3, p=0.7, q=0.2, r=0.7),
         (d=2, s=0.3, p=1.0, q=0.3, r=0.7),
         (d=3, s=0.3, p=0.5, q=0.3, r=0.7)]
us = [0.032, 0.016, 0.008, 0.004, 0.002]
Ns = 0:3
floor_level = 1e-11

confluent(d, p) = !isinteger(p) && isinteger(p + d / 2)

# First exponent of u omitted by the truncation at order N: the next binomial
# power N+1 (absent for integer p < N+1) or the next hole-volume power
# p + d/2 + k >= N+1 (absent for even d and noninteger p).
function next_exponent(d, p, N)
    binomial_next = isinteger(p) && p < N + 1 ? Inf : N + 1.0
    hole_next = iseven(d) && !isinteger(p) ? Inf :
                p + d / 2 + max(0, ceil(Int, N + 1 - p - d / 2))
    return min(binomial_next, hole_next)
end

rows = String["d,s,p,q,r,u,full,N,expansion,relative_residual"]
for c in cases
    (; d, s, p, q, r) = c
    full = [radial_action_regularized(d, s, r * sqrt(u), 1.0, r, p, q;
                                      rtol=1e-10, maxdepth=32) for u in us]
    @printf("d=%d s=%.2f p=%.2f q=%.2f r=%.2f%s\n", d, s, p, q, r,
            confluent(d, p) ? "  (confluent: logarithmic terms)" : "")
    for N in Ns
        expn = [small_hole_expansion(d, s, r * sqrt(u), r, p, q; N) for u in us]
        rel = abs.(full .- expn) ./ abs.(full)
        fitted = min(rel[1], rel[2]) > 0 ?
                 @sprintf("%.2f", log(rel[1] / rel[2]) / log(us[1] / us[2])) : "unresolved"
        floor_note = min(rel[1], rel[2]) <= floor_level ? " [near numerical floor]" : ""
        @printf("  N=%d  rel. residual at u=%.3f: %.2e   at u=%.3f: %.2e   exponent %s%s (predicted %.1f%s)\n",
                N, us[1], rel[1], us[end], rel[end], fitted, floor_note, next_exponent(d, p, N),
                confluent(d, p) && next_exponent(d, p, N) >= p + d / 2 ? ", with log" : "")
        for (u, f, e, re) in zip(us, full, expn, rel)
            push!(rows, join((d, s, p, q, r, u, f, N, e, re), ","))
        end
    end
    if confluent(d, p)
        n = Int(p + d / 2)
        uf = [0.064; us]
        fullf = [radial_action_regularized(d, s, r * sqrt(u), 1.0, r, p, q;
                                           rtol=1e-10, maxdepth=32) for u in uf]
        res = fullf .- [small_hole_expansion(d, s, r * sqrt(u), r, p, q; N=n - 1) for u in uf]
        V = hcat(uf .^ n, uf .^ n .* log.(uf), uf .^ (n + 1), uf .^ (n + 1) .* log.(uf))
        B = (V \ res)[2]
        g0 = hole_volume_coefficients(d, s, q, r, 0)[1]
        binom = prod((p - i) / (i + 1) for i in 0:(n - 1))
        Bpred = fractional_laplacian_constant(d, s) * g0 * (-1)^n * binom * r^(2n)
        @printf("  coefficient of u^%d log u: fitted %.6e, predicted %.6e (rel. diff %.1e)\n",
                n, B, Bpred, abs(B - Bpred) / abs(Bpred))
    end
end
write(joinpath(outdir, "small_hole_expansion.csv"), join(rows, "\n") * "\n")
