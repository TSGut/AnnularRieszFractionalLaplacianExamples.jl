# Figure 5. Restrict the polynomial examples of Figure 4 to the line x₁ = 0.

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

function complete_action(d, s, a, b, r, p, q)
    if r < a
        return -fractional_laplacian_constant(d, s) *
               hole_pf_quad(d, s, a, b, r, p, q; rtol=1e-9, maxdepth=30)
    elseif r > b
        return -fractional_laplacian_constant(d, s) *
               exterior_pf_quad(d, s, a, b, r, p, q; rtol=1e-9, maxdepth=30)
    end
    radial_action_regularized(d, s, a, b, r, p, q; rtol=2e-8, maxdepth=28)
end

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
cache = joinpath(outdir, "shell_domain_radial_actions.csv")
cache_is_current = isfile(cache) && occursin("degree_three_action", first(readlines(cache)))
if refresh || !cache_is_current
    radii = radial_grid(a, b, sqrt(2) * extent)
    radial_parameters = ((d, s, s), (d, s + 1, s), (d + 2, s, s),
                         (d + 4, s, s), (d + 4, s + 1, s), (d + 6, s, s))
    values = [[complete_action(dimension, s, a, b, r, p, q) for r in radii]
              for (dimension, p, q) in radial_parameters]
    open(cache, "w") do io
        println(io, "radius,d,s,alpha,outer_radius,base_action,shifted_action," *
                    "harmonic_action,degree_two_action,degree_two_shifted_action," *
                    "degree_three_action")
        for i in eachindex(radii)
            println(io, join((radii[i], d, s, a, b,
                              (column[i] for column in values)...), ","))
        end
    end
end

data = readdlm(cache, ',', Float64, '\n'; header=true)[1]
radii = data[:, 1]
base_action = data[:, 6]
shifted_action = data[:, 7]
degree_one_action = data[:, 8]
degree_two_action = data[:, 9]
degree_two_shifted_action = data[:, 10]
degree_three_action = data[:, 11]
# Reflect the radial data across the origin. On x₁ = 0 the odd harmonics vanish.
positive_coordinates = [r for r in radii if r <= extent]
x = sort!(unique(vcat(-positive_coordinates, positive_coordinates)))
base = [interpolate(radii, base_action, abs(y)) for y in x]
radial_monomial = [a^2 * interpolate(radii, base_action, abs(y)) +
                   interpolate(radii, shifted_action, abs(y)) for y in x]
degree_one = [0.0 * interpolate(radii, degree_one_action, abs(y)) for y in x]
degree_two = [-y^2 * interpolate(radii, degree_two_action, abs(y)) for y in x]
degree_three = [0.0 * interpolate(radii, degree_three_action, abs(y)) for y in x]
degree_two_radial = [-y^2 * (a^2 * interpolate(radii, degree_two_action, abs(y)) +
                             interpolate(radii, degree_two_shifted_action, abs(y)))
                     for y in x]

open(joinpath(outdir, "shell_domain_x1_zero_cut.csv"), "w") do io
    println(io, "x1,x2,base_action,radial_monomial_action,degree_one_action," *
                "degree_two_action,degree_three_action,degree_two_radial_action")
    for i in eachindex(x)
        println(io, join((0.0, x[i], base[i], radial_monomial[i], degree_one[i],
                          degree_two[i], degree_three[i], degree_two_radial[i]), ","))
    end
end

hole_color = RGB(239 / 255, 184 / 255, 112 / 255)
support_color = RGB(82 / 255, 176 / 255, 133 / 255)
exterior_color = RGB(116 / 255, 155 / 255, 208 / 255)
ymin, ymax = extrema(vcat(base, radial_monomial))
ylimits = (-5.0, ymax + 0.04 * (ymax - ymin))

function line_figure(values; show_y=false)
    figure = plot(xlims=(-extent, extent), ylims=ylimits, xlabel=L"x_2",
        ylabel=show_y ? L"(-\Delta)^s u(0,x_2)" : "", framestyle=:box,
        legend=false, guidefontsize=15, tickfontsize=14, linewidth=2.2)
    vspan!(figure, [-extent, -b]; color=exterior_color, alpha=0.18, label="")
    vspan!(figure, [-b, -a]; color=support_color, alpha=0.18, label="")
    vspan!(figure, [-a, a]; color=hole_color, alpha=0.18, label="")
    vspan!(figure, [a, b]; color=support_color, alpha=0.18, label="")
    vspan!(figure, [b, extent]; color=exterior_color, alpha=0.18, label="")
    plot!(figure, x, values; color=cgrad(:viridis, 6, categorical=true)[1],
          linewidth=2.2, label="")
    figure
end

figures = ((line_figure(base; show_y=true), "shell_domain_x1_zero_weight"),
           (line_figure(radial_monomial), "shell_domain_x1_zero_radial_monomial"))
for (figure, name) in figures
    plot!(figure; size=(650, 480), left_margin=5Plots.mm, right_margin=5Plots.mm,
          bottom_margin=6Plots.mm, top_margin=2Plots.mm)
    savefig(figure, joinpath(outdir, name * ".pdf"))
    savefig(figure, joinpath(outdir, name * ".png"))
end
