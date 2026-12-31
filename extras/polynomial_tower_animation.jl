ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.Riesz
using LaTeXStrings
using Plots
using Plots.PlotMeasures: mm

gr()
default(fontfamily="Computer Modern", titlefontsize=16, guidefontsize=14,
        tickfontsize=12, colorbar_tickfontsize=12)

const FPS = 20
const LINGER_FRAMES = 24
const TRANSITION_FRAMES = 10
const OUTDIR = joinpath(@__DIR__, "output")

function radial_grid(a, b, rmax; n=280, clustered=48)
    rs = collect(range(0, rmax; length=n))
    distances = 10.0 .^ range(-3.2, -1.2; length=clustered)
    for endpoint in (a, b), sign in (-1, 1)
        append!(rs, endpoint .+ sign .* distances)
    end
    filter!(r -> 0 <= r <= rmax && abs(r - a) > 5e-4 && abs(r - b) > 5e-4, rs)
    return sort!(unique(rs))
end

function interpolate(rs, values, r)
    r <= first(rs) && return first(values)
    r >= last(rs) && return last(values)
    i = clamp(searchsortedlast(rs, r), 1, length(rs) - 1)
    t = (r - rs[i]) / (rs[i + 1] - rs[i])
    return (1 - t) * values[i] + t * values[i + 1]
end

function tower_fields(coords, rs, d, sigma, a, b)
    fields = Matrix{Float64}[]
    for ell in 0:6
        radial = [radial_potential_quad(d + 2ell, sigma, a, b, r, sigma, sigma;
                                        rtol=2e-9) for r in rs]
        A = Matrix{Float64}(undef, length(coords), length(coords))
        for (j, y) in enumerate(coords), (i, x) in enumerate(coords)
            r = hypot(x, y)
            A[j, i] = real(complex(x, y)^ell) * interpolate(rs, radial, r)
        end
        push!(fields, A)
    end
    return fields
end

function symmetric_limit(fields; fraction=0.995)
    magnitudes = sort!(abs.(vcat((vec(A) for A in fields)...)))
    return magnitudes[ceil(Int, fraction * length(magnitudes))]
end

function fieldplot(coords, values, limit)
    p = heatmap(coords, coords, values; c=:balance, clims=(-limit, limit),
                aspect_ratio=:equal, xlims=extrema(coords), ylims=extrema(coords),
                xlabel=L"x_1", ylabel=L"x_2", colorbar=true,
                framestyle=:box, size=(650, 600), margin=4mm)
    theta = range(0, 2pi; length=500)
    for radius in (0.5, 1.0)
        plot!(p, radius .* cos.(theta), radius .* sin.(theta);
              c=:black, lw=0.9, alpha=0.8, label="")
    end
    return p
end

function make_animation()
    d, sigma, a, b = 2, 0.3, 0.5, 1.0
    extent = 1.5
    coords = collect(range(-extent, extent; length=321))
    rs = radial_grid(a, b, sqrt(2) * extent)
    fields = tower_fields(coords, rs, d, sigma, a, b)
    limit = symmetric_limit(fields)
    animation = Animation()

    for index in eachindex(fields)
        nextindex = index == lastindex(fields) ? firstindex(fields) : index + 1
        for _ in 1:LINGER_FRAMES
            frame(animation, fieldplot(coords, fields[index], limit))
        end
        for step in 1:TRANSITION_FRAMES
            t = (1 - cospi(step / TRANSITION_FRAMES)) / 2
            values = step == TRANSITION_FRAMES ? fields[nextindex] :
                     (1 - t) .* fields[index] .+ t .* fields[nextindex]
            frame(animation, fieldplot(coords, values, limit))
        end
    end

    mkpath(OUTDIR)
    output = joinpath(OUTDIR, "riesz_polynomial_tower.gif")
    gif(animation, output; fps=FPS, loop=0)
    println("wrote $output")
end

make_animation()
