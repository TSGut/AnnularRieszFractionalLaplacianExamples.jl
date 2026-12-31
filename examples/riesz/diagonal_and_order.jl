# Figure 14. Examine the diagonal singularity and the dependence on the order.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.Riesz
using LaTeXStrings
using Plots

gr()
default(fontfamily="Computer Modern", titlefontsize=15, guidefontsize=14,
        tickfontsize=12, legendfontsize=11)

outdir = joinpath(@__DIR__, "output")
mkpath(outdir)

# Include both removable orders explicitly in the sweep and in the quadrature checks.
orders = sort!(unique(vcat(collect(range(0.16, 1.34; length=121)), [0.5, 1.0])))
values = [riesz_potential_closed(3, sigma, 0.5, 1.0, 0.72, 0.4, 0.7)
          for sigma in orders]
order_figure = plot(orders, values; color=:navy, linewidth=2.2,
    label="closed form", xlabel=L"\sigma", ylabel=L"I_{2\sigma}u(0.72)",
    framestyle=:box, size=(520, 390), legend=:topright)
checks = [0.22, 0.38, 0.5, 0.64, 0.86, 1.0, 1.16, 1.30]
scatter!(order_figure, checks,
    [radial_potential_quad(3, sigma, 0.5, 1.0, 0.72, 0.4, 0.7)
     for sigma in checks]; color=:orange, marker=:star5, markersize=7,
    markerstrokewidth=0, label="ordinary quadrature")
vline!(order_figure, [0.5, 1.0]; color=:black, linestyle=:dot,
       alpha=0.55, label="")
savefig(order_figure, joinpath(outdir, "order_continuity.pdf"))
savefig(order_figure, joinpath(outdir, "order_continuity.png"))

# Approach the diagonal from above at fixed r for orders below, at and above 1/2.
deltas = 10.0 .^ range(-6, -0.5; length=180)
kernel_figure = plot(xscale=:log10, yscale=:log10, xlabel="|ρ-r|",
    ylabel="radial Riesz kernel", framestyle=:box, legend=:topright,
    size=(520, 390))
r = 0.72
for sigma in (0.25, 0.5, 0.75)
    kernel = [radial_kernel_closed(2, sigma, r, r + delta) * (r + delta)
              for delta in deltas]
    plot!(kernel_figure, deltas, kernel; linewidth=2,
          label=latexstring("\\sigma=", sigma))
end
savefig(kernel_figure, joinpath(outdir, "diagonal_kernel.pdf"))
savefig(kernel_figure, joinpath(outdir, "diagonal_kernel.png"))
