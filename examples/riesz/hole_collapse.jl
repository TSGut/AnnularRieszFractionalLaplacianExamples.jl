# Figure 15. Track the central peak of the potential as the hole shrinks.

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

function radial_grid(a, b, rmax; n=230, clustered=42)
    radii = collect(range(0, rmax; length=n))
    distances = 10.0 .^ range(-3.2, -1.2; length=clustered)
    for endpoint in (a, b), sign in (-1, 1)
        append!(radii, endpoint .+ sign .* distances)
    end
    # Keep the origin even when the inner radius is smaller than the usual cutoff.
    filter!(r -> 0 <= r <= rmax && abs(r - a) > min(5e-4, a / 2) &&
                 abs(r - b) > 5e-4, radii)
    sort!(unique(radii))
end

function interpolate(radii, values, r)
    r <= first(radii) && return first(values)
    r >= last(radii) && return last(values)
    i = clamp(searchsortedlast(radii, r), 1, length(radii) - 1)
    t = (r - radii[i]) / (radii[i + 1] - radii[i])
    (1 - t) * values[i] + t * values[i + 1]
end

d, sigma = 2, 0.3
p = q = -sigma  # endpoint behaviour of the Riesz equilibrium density
# Match the six frames in Figure 7, including the two unrounded radii.
alphas = (2 / 3, 1 / 2, 1 / 3, 1 / 6,
          (1 + cospi(95 / 120)) / 3, (1 + cospi(119 / 120)) / 3)
extent = 1.5
coordinates = collect(range(-extent, extent; length=321))
fields = Matrix{Float64}[]
for a in alphas
    radii = radial_grid(a, 1.0, sqrt(2) * extent)
    values = [radial_potential_quad(d, sigma, a, 1.0, r, p, q; rtol=2e-9)
              for r in radii]
    push!(fields, [interpolate(radii, values, hypot(x, y))
                   for y in coordinates, x in coordinates])
end

limit = maximum(maximum(values) for values in fields)
theta = range(0, 2pi; length=500)
for (index, (a, values)) in enumerate(zip(alphas, fields))
    figure = heatmap(coordinates, coordinates, values;
        color=:viridis, clims=(0, limit), colorbar=false, aspect_ratio=:equal,
        xlims=extrema(coordinates), ylims=extrema(coordinates),
        xlabel=L"x_1", ylabel=L"x_2", framestyle=:box, size=(420, 390))
    for radius in (a, 1.0)
        plot!(figure, radius .* cos.(theta), radius .* sin.(theta);
              color=:black, linewidth=0.7, alpha=0.75, label="")
    end
    savefig(figure, joinpath(outdir, "hole_collapse_$(index).pdf"))
    savefig(figure, joinpath(outdir, "hole_collapse_$(index).png"))
end

color_values = collect(range(0, limit; length=300))
colorbar = heatmap([0, 1], color_values, hcat(color_values, color_values);
    color=:viridis, clims=(0, limit), colorbar=false, xticks=false,
    xaxis=false, size=(145, 900), framestyle=:box, tickfontsize=18,
    left_margin=10mm, right_margin=1mm)
savefig(colorbar, joinpath(outdir, "hole_collapse_colorbar.pdf"))
savefig(colorbar, joinpath(outdir, "hole_collapse_colorbar.png"))

# Measure the increase at the origin for each tenfold decrease in the radius.
central = [radial_potential_quad(d, sigma, 10.0^(-k), 1.0, 0.0, p, q; rtol=1e-11)
           for k in 2:5]
println("Central increases per decade = ", diff(central))
