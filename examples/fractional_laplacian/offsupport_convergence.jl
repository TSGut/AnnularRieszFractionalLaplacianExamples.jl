# Figure 6. Compare the truncated series with quadrature in the hole and exterior.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
using LaTeXStrings
using Plots
using SpecialFunctions: beta

gr()
default(fontfamily="Computer Modern", titlefontsize=15, guidefontsize=14,
        tickfontsize=13, legendfontsize=12)

outdir = joinpath(@__DIR__, "output")
mkpath(outdir)

# Single-sum form of the Appell F2 hole formula (Proposition prop:hole):
# inner Gauss factors 2F1(s + 1 + k, q + 1; p + q + 2; 1 - a^2/b^2).
function hole_errors(d, s, a, b, r, p, q, orders)
    lambda = (d + 2s) / 2
    y = 1 - a^2 / b^2
    xi = r^2 / b^2
    prefactor = surface_area_sphere(d - 1) / 2 * (b^2 - a^2)^(p + q + 1) *
                b^(-2 - 2s) * beta(p + 1, q + 1)
    reference = hole_pf_quad(d, s, a, b, r, p, q; rtol=1e-13, maxdepth=34)
    total = 0.0
    coefficient = 1.0
    errors = Float64[]
    for k in 0:maximum(orders)
        total += coefficient * hyp2f1(s + 1 + k, q + 1, p + q + 2, y)
        k in orders && push!(errors, abs(prefactor * total - reference) / abs(reference))
        coefficient *= (lambda + k) * (s + 1 + k) /
                       ((d / 2 + k) * (k + 1)) * xi
    end
    errors
end

# Single-sum form of the Kampe de Feriet exterior formula (Proposition prop:exterior):
# inner Gauss factors 2F1(gamma + k, p + 1; p + q + 2; 1 - a^2/b^2).
function exterior_errors(d, s, a, b, r, p, q, orders)
    lambda = (d + 2s) / 2
    gamma_ = p + q + 1 + d / 2
    y = 1 - a^2 / b^2
    z = a^2 / r^2
    prefactor = surface_area_sphere(d - 1) / 2 * (b^2 - a^2)^(p + q + 1) *
                a^(2p + d) * b^(-2p - 2) * beta(p + 1, q + 1) * r^(-(d + 2s))
    reference = exterior_pf_quad(d, s, a, b, r, p, q; rtol=1e-13, maxdepth=34)
    total = 0.0
    coefficient = 1.0
    errors = Float64[]
    for k in 0:maximum(orders)
        if k > 0
            n = k - 1
            coefficient *= (lambda + n) * (s + 1 + n) /
                           ((d / 2 + n) * k) * z
        end
        total += coefficient * hyp2f1(gamma_ + k, p + 1, p + q + 2, y)
        k in orders && push!(errors, abs(prefactor * total - reference) / abs(reference))
    end
    errors
end

s, a, b, p, q = 0.3, 0.5, 1.0, 0.3, 0.3
dimensions = (2, 3, 4, 5)
colors = ("#2C9B6B", "#8055B8", "#D95F02", "#3366AA")
floor = 1e-16
# The partial sum through k = N contains N + 1 terms, including the constant.
orders = collect(0:2:54)

function convergence_figure(ratio, rate_label, error_function)
    figure = plot(yscale=:log10, ylims=(floor, 5.0),
        yticks=10.0 .^ (0:-2:-16), xlabel="truncation order N",
        ylabel="relative error", legend=:topright, grid=:both,
        size=(680, 540), left_margin=8Plots.mm, right_margin=4Plots.mm,
        bottom_margin=8Plots.mm, top_margin=4Plots.mm)
    envelope = 0.0
    for (d, color) in zip(dimensions, colors)
        errors = max.(error_function(d, orders), floor)
        envelope = max(envelope, first(errors))
        plot!(figure, orders, errors; color, marker=:circle, markersize=4.5,
              markerstrokewidth=0, linewidth=1.8, label="d=$d")
    end
    plot!(figure, orders, envelope .* ratio .^ orders; color=:gray35,
          linestyle=:dot, linewidth=1.8, label=rate_label)
    figure
end

hole = convergence_figure((0.35 / a)^2, L"\mathrm{rate}\ (r/\alpha)^2",
    (d, orders) -> hole_errors(d, s, a, b, 0.35, p, q, orders))
exterior = convergence_figure(1 / 1.5^2, L"\mathrm{rate}\ r^{-2}",
    (d, orders) -> exterior_errors(d, s, a, b, 1.5, p, q, orders))
for (figure, name) in ((hole, "offsupport_convergence_a"),
                       (exterior, "offsupport_convergence_b"))
    savefig(figure, joinpath(outdir, name * ".pdf"))
    savefig(figure, joinpath(outdir, name * ".png"))
end
