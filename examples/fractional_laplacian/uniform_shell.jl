# Figure 3. Evaluate the fractional Laplacian of the indicator inside and outside the shell.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
using DelimitedFiles
using LaTeXStrings
using Plots

gr()
default(fontfamily="Computer Modern", titlefontsize=15, guidefontsize=14,
        tickfontsize=13, legendfontsize=12)

outdir = joinpath(@__DIR__, "output")
mkpath(outdir)
refresh = !("--replot" in ARGS)

# Cluster points on both sides of each boundary and omit the boundary itself.
function radial_grid(a, b, maximum_radius; n_uniform=500, n_cluster=100,
                     minimum_distance=1e-5, maximum_distance=5e-2)
    radii = collect(range(0, maximum_radius; length=n_uniform))
    distances = 10.0 .^ range(log10(minimum_distance), log10(maximum_distance);
                              length=n_cluster)
    for endpoint in (a, b), sign in (-1, 1)
        append!(radii, endpoint .+ sign .* distances)
    end
    filter!(r -> 0 <= r <= maximum_radius &&
                 abs(r - a) >= minimum_distance &&
                 abs(r - b) >= minimum_distance, radii)
    sort!(unique(radii))
end

function interpolate(radii, values, r)
    r <= 0 && return first(values)
    r >= last(radii) && return last(values)
    i = clamp(searchsortedlast(radii, r), 1, length(radii) - 1)
    t = (r - radii[i]) / (radii[i + 1] - radii[i])
    (1 - t) * values[i] + t * values[i + 1]
end

d, s, a, b = 2, 0.3, 0.5, 1.0
extent = 1.5
cache = joinpath(outdir, "uniform_shell_radial_action.csv")
if refresh || !isfile(cache)
    radii = radial_grid(a, b, sqrt(2) * extent)
    values = [uniform_shell_action(d, s, a, b, r) for r in radii]
    open(cache, "w") do io
        println(io, "radius,d,s,alpha,outer_radius,uniform_shell_action")
        for i in eachindex(radii)
            println(io, join((radii[i], d, s, a, b, values[i]), ","))
        end
    end
end

# Interpolate the radial values onto the square used for both panels.
data = readdlm(cache, ',', Float64, '\n'; header=true)[1]
radii = data[:, 1]
values = data[:, 6]
coordinates = collect(range(-extent, extent; length=601))
weight = Matrix{Float64}(undef, length(coordinates), length(coordinates))
action = similar(weight)
for (j, y) in enumerate(coordinates), (i, x) in enumerate(coordinates)
    r = hypot(x, y)
    weight[j, i] = a < r < b ? 1.0 : 0.0
    action[j, i] = interpolate(radii, values, r)
end

magnitudes = sort([abs(value) for value in action if isfinite(value)])
limit = max(magnitudes[clamp(ceil(Int, 0.99 * length(magnitudes)),
                             1, length(magnitudes))], eps())
theta = range(0, 2pi; length=400)

function panel(values; show_y=false, limits=(-limit, limit))
    figure = heatmap(coordinates, coordinates, values; color=:viridis,
        clims=limits, colorbar=false, aspect_ratio=:equal,
        xlims=(-extent, extent), ylims=(-extent, extent), xlabel=L"x_1",
        ylabel=show_y ? L"x_2" : "", guidefontsize=17, tickfontsize=16,
        xticks=(-1:1), yticks=show_y ? (-1:1) : false, framestyle=:box)
    plot!(figure, a .* cos.(theta), a .* sin.(theta);
          color=:black, linewidth=1.8, label="")
    plot!(figure, b .* cos.(theta), b .* sin.(theta);
          color=:black, linewidth=1.8, label="")
    figure
end

for (figure, name, show_y) in
    ((panel(weight; show_y=true, limits=(0.0, 1.0)), "uniform_shell_weight", true),
     (panel(action), "uniform_shell_action", false))
    plot!(figure; size=(500, 500), left_margin=show_y ? 7Plots.mm : 2Plots.mm,
          right_margin=2Plots.mm, bottom_margin=7Plots.mm, top_margin=2Plots.mm)
    savefig(figure, joinpath(outdir, name * ".pdf"))
    savefig(figure, joinpath(outdir, name * ".png"))
end

ticks = collect(range(-limit, limit; length=5))
color_values = collect(range(-limit, limit; length=256))
colorbar = heatmap([0.0], color_values, reshape(color_values, :, 1);
    color=:viridis, clims=(-limit, limit), colorbar=false, legend=false,
    xticks=false, xlims=(-0.5, 0.5), yticks=(ticks,
        [string(round(tick; sigdigits=3)) for tick in ticks]),
    ymirror=true, ylims=(-limit, limit), tickfontsize=18,
    framestyle=:box, size=(150, 400), left_margin=1Plots.mm,
    right_margin=20Plots.mm, top_margin=2Plots.mm, bottom_margin=2Plots.mm)
savefig(colorbar, joinpath(outdir, "uniform_shell_colorbar.pdf"))
savefig(colorbar, joinpath(outdir, "uniform_shell_colorbar.png"))
