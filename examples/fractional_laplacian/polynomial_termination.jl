# Part I. Polynomial closure on the ball and shell.
#
# On the ball, (-Δ)^s[(1-|x|^2)^s] is constant, and more generally the critical
# weight maps polynomials to polynomials. Here we evaluate
#   F(r) = (-Δ)^s[(|x|^2-α^2)^s (1-|x|^2)^s 1_{α<|x|<1}](r)
# at Chebyshev points of r^2 in (α^2, 1) and report the relative maximum error of
# the best (least-squares) polynomial fit in r^2 of each degree k. A polynomial of
# degree K would be reproduced to the evaluation accuracy from k = K on.
# The ball case (α = 0, weight (1-|x|^2)^s) is included as a control.

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
using Printf

outdir = joinpath(@__DIR__, "output")
mkpath(outdir)

function fit_residuals(F, α; npts=40, kmax=14)
    # Chebyshev points of u = r^2, kept slightly inside (α^2, 1)
    us = [(α^2 + 1) / 2 + (1 - α^2) / 2 * 0.95cos((2j - 1)π / (2npts)) for j in 1:npts]
    vals = [F(sqrt(u)) for u in us]
    x = (2 .* us .- (α^2 + 1)) ./ (1 - α^2)
    map(0:kmax) do k
        V = hcat([x .^ j for j in 0:k]...)
        maximum(abs.(V * (V \ vals) .- vals)) / maximum(abs.(vals))
    end
end

cases = [(label="ball (control)", d=2, s=0.3, α=0.0, p=0.0, q=0.3),
         (label="shell", d=2, s=0.3, α=0.5, p=0.3, q=0.3),
         (label="shell", d=2, s=0.3, α=0.2, p=0.3, q=0.3),
         (label="shell", d=3, s=0.3, α=0.5, p=0.3, q=0.3)]

rows = String["label,d,s,alpha,p,q,degree,relative_fit_error"]
for c in cases
    F(r) = radial_action_regularized(c.d, c.s, c.α, 1.0, r, c.p, c.q; rtol=1e-10, maxdepth=32)
    res = fit_residuals(F, c.α)
    @printf("%-15s d=%d s=%.1f α=%.1f: %s\n", c.label, c.d, c.s, c.α,
            join([@sprintf("%.1e", x) for x in res], " "))
    for (k, e) in enumerate(res)
        push!(rows, join((c.label, c.d, c.s, c.α, c.p, c.q, k - 1, e), ","))
    end
end
write(joinpath(outdir, "polynomial_termination.csv"), join(rows, "\n") * "\n")

# Evaluation error at the fit nodes of the d = 2, α = 0.2 shell case: the
# regularised evaluator against the closed form, on the scale of the fit
# residual, and the degree-14 residual when the closed-form values are fitted.
let d = 2, s = 0.3, α = 0.2, p = 0.3, q = 0.3
    regularized(r) = radial_action_regularized(d, s, α, 1.0, r, p, q; rtol=1e-10, maxdepth=32)
    closed(r) = radial_action_closed(d, s, α, 1.0, r, p, q)
    npts = 40
    us = [(α^2 + 1) / 2 + (1 - α^2) / 2 * 0.95cos((2j - 1)π / (2npts)) for j in 1:npts]
    a = [regularized(sqrt(u)) for u in us]
    b = [closed(sqrt(u)) for u in us]
    @printf("α=0.2 nodes: max |regularised - closed| / max |F| = %.1e\n",
            maximum(abs.(a .- b)) / maximum(abs.(a)))
    @printf("α=0.2 degree-14 residual from closed-form values: %.3e\n",
            last(fit_residuals(closed, α)))
end
