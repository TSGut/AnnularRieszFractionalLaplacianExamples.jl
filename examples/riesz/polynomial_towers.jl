# Figure 11. Plot the Riesz potentials of polynomial multiples of the shell weight.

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

d, sigma, a, b = 2, 0.3, 0.5, 1.0
extent = 1.5
coordinates = collect(range(-extent, extent; length=401))
radii = radial_grid(a, b, sqrt(2) * extent)
p = q = -sigma  # endpoint behaviour of the Riesz equilibrium density

# Use dimension d + 2ℓ for a harmonic of degree ℓ. The shifted weight adds a factor r² − a².
base = [radial_potential_quad(d, sigma, a, b, r, p, q; rtol=2e-9) for r in radii]
shifted = [radial_potential_quad(d, sigma, a, b, r, p + 1, q; rtol=2e-9) for r in radii]
degree_one = [radial_potential_quad(d + 2, sigma, a, b, r, p, q; rtol=2e-9) for r in radii]
degree_two = [radial_potential_quad(d + 4, sigma, a, b, r, p, q; rtol=2e-9) for r in radii]
degree_two_shifted = [radial_potential_quad(d + 4, sigma, a, b, r, p + 1, q; rtol=2e-9) for r in radii]
degree_three = [radial_potential_quad(d + 6, sigma, a, b, r, p, q; rtol=2e-9) for r in radii]

# Restore the harmonic factors on the square and form r² as a² + (r² − a²).
arrays = [zeros(length(coordinates), length(coordinates)) for _ in 1:6]
for (j, y) in enumerate(coordinates), (i, x) in enumerate(coordinates)
    r = hypot(x, y)
    radial_base = interpolate(radii, base, r)
    radial_degree_two = interpolate(radii, degree_two, r)
    V2 = x^2 - y^2
    V3 = x^3 - 3x * y^2
    arrays[1][j, i] = radial_base
    arrays[2][j, i] = a^2 * radial_base + interpolate(radii, shifted, r)
    arrays[3][j, i] = x * interpolate(radii, degree_one, r)
    arrays[4][j, i] = V2 * radial_degree_two
    arrays[5][j, i] = V3 * interpolate(radii, degree_three, r)
    arrays[6][j, i] = V2 * (a^2 * radial_degree_two +
                             interpolate(radii, degree_two_shifted, r))
end

magnitudes = sort!(abs.(vcat((vec(A) for A in arrays)...)))
limit = magnitudes[clamp(ceil(Int, 0.99 * length(magnitudes)), 1, length(magnitudes))]
theta = range(0, 2pi; length=500)
names = ("basis_base", "basis_radial_monomial", "basis_degree_one",
         "basis_degree_two", "basis_degree_three", "basis_degree_two_radial")
for (values, name) in zip(arrays, names)
    figure = heatmap(coordinates, coordinates, values;
        color=:balance, clims=(-limit, limit), colorbar=false,
        aspect_ratio=:equal, xlims=extrema(coordinates), ylims=extrema(coordinates),
        xlabel=L"x_1", ylabel=L"x_2", framestyle=:box, size=(420, 390))
    for radius in (a, b)
        plot!(figure, radius .* cos.(theta), radius .* sin.(theta);
              color=:black, linewidth=0.7, alpha=0.75, label="")
    end
    saveboth(figure, name)
end

color_values = collect(range(-limit, limit; length=300))
colorbar = heatmap([0, 1], color_values, hcat(color_values, color_values);
    color=:balance, clims=(-limit, limit), colorbar=false, xticks=false,
    xaxis=false, size=(145, 900), framestyle=:box, tickfontsize=18,
    left_margin=10mm, right_margin=1mm)
saveboth(colorbar, "basis_colorbar")
