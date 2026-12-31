# Figure 4. Use radial actions in shifted dimensions to plot polynomial multiples of the shell weight.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
using DelimitedFiles
using Gamma: gamma
using LaTeXStrings
using Plots
using SpecialFunctions: beta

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

function shell_grid(a, b, maximum_radius; n_uniform=500, n_cluster=100,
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

function ball_grid(maximum_radius; n_uniform=500, n_cluster=100,
                   minimum_distance=1e-5, maximum_distance=5e-2)
    radii = collect(range(0, maximum_radius; length=n_uniform))
    distances = 10.0 .^ range(log10(minimum_distance), log10(maximum_distance);
                              length=n_cluster)
    append!(radii, 1 .- distances, 1 .+ distances)
    filter!(r -> 0 <= r <= maximum_radius && abs(r - 1) >= minimum_distance, radii)
    sort!(unique(radii))
end

function interpolate(radii, values, r)
    r <= 0 && return first(values)
    r >= last(radii) && return last(values)
    i = clamp(searchsortedlast(radii, r), 1, length(radii) - 1)
    t = (r - radii[i]) / (radii[i + 1] - radii[i])
    (1 - t) * values[i] + t * values[i + 1]
end

dkk_eigenvalue(d, s, ell, n) =
    4.0^s * gamma(1 + s + n) * gamma(d / 2 + ell + s + n) /
    (gamma(n + 1) * gamma(d / 2 + ell + n))

function ball_exterior_action(d, s, p, r)
    A = (d + 2s) / 2
    B = s + 1
    c = d / 2
    z = r^(-2)
    e = c + p + s + 1
    hypergeometric = p == 0 ? hyp2f1(A, B, e, z) :
        hyp2f1(A, B, e, z) +
        z * A * B / (c * e) * hyp2f1(A + 1, B + 1, e + 1, z)
    potential = surface_area_sphere(d - 1) / 2 * r^(-(d + 2s)) *
                beta(c + p, s + 1) * hypergeometric
    -fractional_laplacian_constant(d, s) * potential
end

function ball_action(d, s, p, r)
    if r < 1
        lambda_zero = dkk_eigenvalue(d, s, 0, 0)
        p == 0 && return lambda_zero
        jacobi_parameter = d / 2 - 1
        denominator = s + jacobi_parameter + 2
        first_jacobi = denominator * r^2 - (jacobi_parameter + 1)
        lambda_one = dkk_eigenvalue(d, s, 0, 1)
        return (lambda_one * first_jacobi +
                (jacobi_parameter + 1) * lambda_zero) / denominator
    elseif r > 1
        return ball_exterior_action(d, s, p, r)
    end
    NaN
end

function write_cache(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for row in rows
            println(io, join(row, ","))
        end
    end
end

d, s, a, b = 2, 0.3, 0.5, 1.0
extent = 1.5
maximum_radius = sqrt(2) * extent
# A solid harmonic of degree ℓ shifts the radial problem from d to d + 2ℓ.
shell_cache = joinpath(outdir, "shell_domain_radial_actions.csv")
cache_is_current = isfile(shell_cache) && occursin("degree_three_action",
                                                   first(readlines(shell_cache)))
if refresh || !cache_is_current
    radii = shell_grid(a, b, maximum_radius)
    base = [complete_action(d, s, a, b, r, s, s) for r in radii]
    shifted = [complete_action(d, s, a, b, r, s + 1, s) for r in radii]
    degree_one = [complete_action(d + 2, s, a, b, r, s, s) for r in radii]
    degree_two = [complete_action(d + 4, s, a, b, r, s, s) for r in radii]
    degree_two_shifted = [complete_action(d + 4, s, a, b, r, s + 1, s)
                          for r in radii]
    degree_three = [complete_action(d + 6, s, a, b, r, s, s) for r in radii]
    rows = ((radii[i], d, s, a, b, base[i], shifted[i], degree_one[i],
             degree_two[i], degree_two_shifted[i], degree_three[i])
            for i in eachindex(radii))
    write_cache(shell_cache,
        ("radius", "d", "s", "alpha", "outer_radius", "base_action",
         "shifted_action", "harmonic_action", "degree_two_action",
         "degree_two_shifted_action", "degree_three_action"), rows)
end

shell_data = readdlm(shell_cache, ',', Float64, '\n'; header=true)[1]
shell_radii = shell_data[:, 1]
shell_radials = [shell_data[:, column] for column in 6:11]

# For comparison, also compute the corresponding fields on the full ball.
ball_cache = joinpath(outdir, "ball_domain_radial_actions.csv")
if refresh || !isfile(ball_cache)
    radii = ball_grid(maximum_radius)
    ball_radials = (
        [ball_action(d, s, 0, r) for r in radii],
        [ball_action(d, s, 1, r) for r in radii],
        [ball_action(d + 2, s, 0, r) for r in radii],
        [ball_action(d + 4, s, 0, r) for r in radii],
        [ball_action(d + 4, s, 1, r) for r in radii],
        [ball_action(d + 6, s, 0, r) for r in radii],
    )
    rows = ((radii[i], d, s, (values[i] for values in ball_radials)...)
            for i in eachindex(radii))
    write_cache(ball_cache,
        ("radius", "d", "s", "base_action", "shifted_action",
         "harmonic_action", "degree_two_action", "degree_two_shifted_action",
         "degree_three_action"), rows)
end

coordinates = collect(range(-extent, extent; length=601))

function tower_fields(radii, radials; inner_radius)
    arrays = [Matrix{Float64}(undef, length(coordinates), length(coordinates))
              for _ in 1:6]
    for (j, y) in enumerate(coordinates), (i, x) in enumerate(coordinates)
        r = hypot(x, y)
        base = interpolate(radii, radials[1], r)
        degree_two = interpolate(radii, radials[4], r)
        V2 = x^2 - y^2
        V3 = x^3 - 3x * y^2
        arrays[1][j, i] = base
        arrays[2][j, i] = inner_radius^2 * base + interpolate(radii, radials[2], r)
        arrays[3][j, i] = x * interpolate(radii, radials[3], r)
        arrays[4][j, i] = V2 * degree_two
        arrays[5][j, i] = V3 * interpolate(radii, radials[6], r)
        arrays[6][j, i] = V2 * (inner_radius^2 * degree_two +
                                 interpolate(radii, radials[5], r))
    end
    arrays
end

shell_fields = tower_fields(shell_radii, shell_radials; inner_radius=a)
magnitudes = sort([abs(value) for values in shell_fields for value in values
                   if isfinite(value)])
limit = max(magnitudes[clamp(ceil(Int, 0.99 * length(magnitudes)),
                             1, length(magnitudes))], eps())
theta = range(0, 2pi; length=400)

function tower_panel(values, inner_radius; show_y=false)
    figure = heatmap(coordinates, coordinates, values; color=:balance,
        clims=(-limit, limit), colorbar=false, aspect_ratio=:equal,
        xlims=(-extent, extent), ylims=(-extent, extent), xlabel=L"x_1",
        ylabel=show_y ? L"x_2" : "", guidefontsize=17, tickfontsize=16,
        xticks=(-1:1), yticks=show_y ? (-1:1) : false, framestyle=:box)
    inner_radius > 0 && plot!(figure,
        inner_radius .* cos.(theta), inner_radius .* sin.(theta);
        color=:black, linewidth=1.8, label="")
    plot!(figure, cos.(theta), sin.(theta); color=:black, linewidth=1.8, label="")
    figure
end

suffixes = ("base", "radial_monomial", "degree_one", "degree_two",
            "degree_three", "degree_two_radial")
for (index, (values, suffix)) in enumerate(zip(shell_fields, suffixes))
    show_y = index in (1, 4)
    figure = tower_panel(values, a; show_y)
    plot!(figure; size=(500, 500), left_margin=show_y ? 7Plots.mm : 2Plots.mm,
          right_margin=2Plots.mm, bottom_margin=7Plots.mm, top_margin=2Plots.mm)
    name = "shell_domain_" * suffix
    savefig(figure, joinpath(outdir, name * ".pdf"))
    savefig(figure, joinpath(outdir, name * ".png"))
end

color_values = collect(range(-limit, limit; length=256))
ticks = filter(t -> abs(t) <= limit + 1e-9, collect(-2.0:0.5:2.0))
colorbar = heatmap([0.0], color_values, reshape(color_values, :, 1);
    color=:balance, clims=(-limit, limit), colorbar=false, legend=false,
    xticks=false, xlims=(-0.5, 0.5), yticks=ticks, ymirror=true,
    ylims=(-limit, limit), tickfontsize=24, framestyle=:box, size=(200, 900),
    left_margin=1Plots.mm, right_margin=20Plots.mm,
    top_margin=2Plots.mm, bottom_margin=2Plots.mm)
savefig(colorbar, joinpath(outdir, "domain_colorbar.pdf"))
savefig(colorbar, joinpath(outdir, "domain_colorbar.png"))
