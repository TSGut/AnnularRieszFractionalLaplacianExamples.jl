# Figure 13. Compare the truncated series with quadrature in the hole and exterior.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.Riesz
using Plots

gr()
default(fontfamily="Computer Modern", titlefontsize=15, guidefontsize=14,
        tickfontsize=12, legendfontsize=11)

outdir = joinpath(@__DIR__, "output")
mkpath(outdir)

dimensions = 2:5
term_counts = 1:22  # N terms include k = 0 through N - 1.
a, sigma = 0.5, 0.3
p = q = -sigma  # endpoint behaviour of the Riesz equilibrium density
hole_radius, exterior_radius = 0.3, 1.5
hole_figure = plot(yscale=:log10, ylims=(1e-16, 1),
    xlabel="number of terms N", ylabel="relative error",
    framestyle=:box, size=(520, 390), legend=false)
exterior_figure = plot(yscale=:log10, ylims=(1e-16, 1),
    xlabel="number of terms N", ylabel="relative error",
    framestyle=:box, size=(520, 390), legend=:bottomleft)

for d in dimensions
    hole_reference = radial_potential_quad(d, sigma, a, 1.0, hole_radius, p, q)
    exterior_reference = radial_potential_quad(d, sigma, a, 1.0, exterior_radius, p, q)
    hole_errors = [max(relerr(hole_potential_truncated(
        d, sigma, a, 1.0, hole_radius, p, q, N), hole_reference), 1e-16) for N in term_counts]
    exterior_errors = [max(relerr(exterior_potential_truncated(
        d, sigma, a, 1.0, exterior_radius, p, q, N), exterior_reference), 1e-16)
        for N in term_counts]
    plot!(hole_figure, term_counts, hole_errors; linewidth=1.8, marker=:circle,
          markersize=2.5, markerstrokewidth=0, label="d=$d")
    plot!(exterior_figure, term_counts, exterior_errors; linewidth=1.8, marker=:circle,
          markersize=2.5, markerstrokewidth=0, label="d=$d")
end

# The geometric factors are (r/a)² in the hole and 1/r² in the exterior.
plot!(hole_figure, term_counts, 0.36 .^ term_counts; color=:black, linestyle=:dot,
      linewidth=1.4, label="predicted rate")
plot!(exterior_figure, term_counts, exterior_radius .^ (-2 .* term_counts);
      color=:black, linestyle=:dot, linewidth=1.4, label="predicted rate")
for (figure, name) in ((hole_figure, "offsupport_hole_convergence"),
                       (exterior_figure, "offsupport_exterior_convergence"))
    savefig(figure, joinpath(outdir, name * ".pdf"))
    savefig(figure, joinpath(outdir, name * ".png"))
end
