# Figure 12. Compare line profiles of the potentials in Figure 11.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.Riesz
using LaTeXStrings
using Plots

gr()
default(fontfamily="Computer Modern", titlefontsize=15, guidefontsize=14,
        tickfontsize=12, legendfontsize=11)

outdir = joinpath(@__DIR__, "output")
mkpath(outdir)

function saveboth(figure, name)
    savefig(figure, joinpath(outdir, name * ".pdf"))
    savefig(figure, joinpath(outdir, name * ".png"))
end

function interpolate(radii, values, r)
    r <= first(radii) && return first(values)
    r >= last(radii) && return last(values)
    i = clamp(searchsortedlast(radii, r), 1, length(radii) - 1)
    t = (r - radii[i]) / (radii[i + 1] - radii[i])
    (1 - t) * values[i] + t * values[i + 1]
end

function radial_grid(a, b, maximum_radius; n=300, clustered=55)
    radii = collect(range(0, maximum_radius; length=n))
    distances = 10.0 .^ range(-3.2, -1.2; length=clustered)
    for endpoint in (a, b), sign in (-1, 1)
        append!(radii, endpoint .+ sign .* distances)
    end
    filter!(r -> 0 <= r <= maximum_radius &&
                 abs(r - a) > 5e-4 && abs(r - b) > 5e-4, radii)
    sort!(unique(radii))
end

d, sigma, a, b = 2, 0.3, 0.5, 1.0
extent = 1.5
radii = radial_grid(a, b, sqrt(2) * extent)
base = [radial_potential_quad(d, sigma, a, b, r, -sigma, -sigma; rtol=2e-9)
        for r in radii]
shifted = [radial_potential_quad(d, sigma, a, b, r, 1 - sigma, -sigma; rtol=2e-9)
           for r in radii]

# On x₁ = 0 the radial factor is even. Combine two weights to recover the r² multiple.
x = collect(range(-extent, extent; length=900))
base_cut = [interpolate(radii, base, abs(t)) for t in x]
monomial_cut = [a^2 * interpolate(radii, base, abs(t)) +
                interpolate(radii, shifted, abs(t)) for t in x]

# Same region colours as the fractional-Laplacian line cuts.
hole_color = RGB(239 / 255, 184 / 255, 112 / 255)
support_color = RGB(82 / 255, 176 / 255, 133 / 255)
exterior_color = RGB(116 / 255, 155 / 255, 208 / 255)

function add_regions!(figure)
    vspan!(figure, [-extent, -b]; color=exterior_color, alpha=0.18, label="")
    vspan!(figure, [-b, -a]; color=support_color, alpha=0.18, label="")
    vspan!(figure, [-a, a]; color=hole_color, alpha=0.18, label="")
    vspan!(figure, [a, b]; color=support_color, alpha=0.18, label="")
    vspan!(figure, [b, extent]; color=exterior_color, alpha=0.18, label="")
end

base_figure = plot(x, base_cut; color=:black, linewidth=2.2, label="",
    xlabel=L"x_2", ylabel=L"I_{2\sigma}u(0,x_2)", xlims=(-extent, extent),
    framestyle=:box, size=(520, 390))
add_regions!(base_figure)
saveboth(base_figure, "linecut_base")

monomial_figure = plot(x, monomial_cut; color=:black, linewidth=2.2, label="",
    xlabel=L"x_2", ylabel=L"I_{2\sigma}u(0,x_2)", xlims=(-extent, extent),
    framestyle=:box, size=(520, 390))
add_regions!(monomial_figure)
saveboth(monomial_figure, "linecut_radial_monomial")
