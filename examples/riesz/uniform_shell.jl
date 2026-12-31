# Figure 10. Evaluate the Riesz potential of a uniform shell by radial quadrature.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.Riesz
using LaTeXStrings
using Plots
using Plots.PlotMeasures: mm

gr()
default(fontfamily="Computer Modern", titlefontsize=15, guidefontsize=14,
        tickfontsize=12, legendfontsize=11)

outdir = joinpath(@__DIR__, "output")
mkpath(outdir)

function saveboth(figure, name)
    savefig(figure, joinpath(outdir, name * ".pdf"))
    savefig(figure, joinpath(outdir, name * ".png"))
end

function radial_grid(a, b, rmax; n=300, clustered=55)
    radii = collect(range(0, rmax; length=n))
    distances = 10.0 .^ range(-3.2, -1.2; length=clustered)
    for endpoint in (a, b), sign in (-1, 1)
        append!(radii, endpoint .+ sign .* distances)
    end
    filter!(r -> 0 <= r <= rmax && abs(r - a) > 5e-4 && abs(r - b) > 5e-4, radii)
    sort!(unique(radii))
end

function interpolate(radii, values, r)
    r <= first(radii) && return first(values)
    r >= last(radii) && return last(values)
    i = clamp(searchsortedlast(radii, r), 1, length(radii) - 1)
    t = (r - radii[i]) / (radii[i + 1] - radii[i])
    (1 - t) * values[i] + t * values[i + 1]
end

function shell_outline!(figure, a, b)
    theta = range(0, 2pi; length=500)
    for radius in (a, b)
        plot!(figure, radius .* cos.(theta), radius .* sin.(theta);
              color=:black, linewidth=0.7, alpha=0.75, label="")
    end
end

d, sigma, a, b = 2, 0.3, 0.5, 1.0
extent = 1.5
coordinates = collect(range(-extent, extent; length=401))
# Evaluate once per radius and interpolate onto the plotting grid.
radii = radial_grid(a, b, sqrt(2) * extent)
values = [radial_potential_quad(d, sigma, a, b, r, 0.0, 0.0; rtol=2e-9)
          for r in radii]
potential = [interpolate(radii, values, hypot(x, y))
             for y in coordinates, x in coordinates]
weight = [a < hypot(x, y) < b ? 1.0 : 0.0
          for y in coordinates, x in coordinates]

weight_figure = heatmap(coordinates, coordinates, weight;
    color=:viridis, clims=(0, 1), colorbar=false, aspect_ratio=:equal,
    xlabel=L"x_1", ylabel=L"x_2", framestyle=:box, size=(420, 390))
saveboth(weight_figure, "uniform_shell_weight")

limit = maximum(potential)
potential_figure = heatmap(coordinates, coordinates, potential;
    color=:viridis, clims=(0, limit), colorbar=false, aspect_ratio=:equal,
    xlims=extrema(coordinates), ylims=extrema(coordinates),
    xlabel=L"x_1", ylabel=L"x_2", framestyle=:box, size=(420, 390))
shell_outline!(potential_figure, a, b)
saveboth(potential_figure, "uniform_shell_potential")

color_values = collect(range(0, limit; length=300))
colorbar = heatmap([0, 1], color_values, hcat(color_values, color_values);
    color=:viridis, clims=(0, limit), colorbar=false, xticks=false,
    xaxis=false, size=(145, 380), framestyle=:box, tickfontsize=18,
    left_margin=10mm, right_margin=1mm)
saveboth(colorbar, "uniform_shell_colorbar")

# Closed form of Corollary riesz:cor:rieszuniformshell against the reference
# quadrature (rtol 1e-12) on 25 radii in each region.
check_radii = vcat(range(0.0, 0.49; length=25), range(0.51, 0.99; length=25),
                   range(1.01, 1.9; length=25))
check_error = maximum(relerr(uniform_shell_potential(d, sigma, a, r),
                             radial_potential_quad(d, sigma, a, b, r, 0.0, 0.0; rtol=1e-12))
                      for r in check_radii)
println("uniform shell: closed form vs quadrature, max relative error ", check_error)
