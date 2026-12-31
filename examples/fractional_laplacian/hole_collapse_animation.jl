# Figure 7. Compute the six shrinking-hole frames and optionally render the animation.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
using LaTeXStrings
using Plots
using Statistics

gr()

const OUTPUT_BASE = joinpath(@__DIR__, "output")
const PAPER_COLOUR_LIMITS = Dict("radial" => 1.715543246022134,
                                 "degree-three" => 1.6544129677048038)
const FIELD = "radial"
const PAPER_MODE = true
const DRAFT_MODE = false
const FORCE_DATA = false
const DATA_ONLY = false
const MAKE_GIF = false
const MAKE_BOUNCE_GIF = false
const NFRAMES = 121
const FPS = 30

FIELD in ("radial", "degree-three") ||
    throw(ArgumentError("FIELD must be radial or degree-three"))
const OUTPUT_ROOT = joinpath(
    OUTPUT_BASE,
    FIELD == "radial" ? "hole_collapse" : "hole_collapse_degree_three",
)

profile_dimension() = FIELD == "radial" ? 2 : 8
field_multiplier(x, y) = FIELD == "radial" ? 1.0 : x^3 - 3x * y^2
animation_basename() = FIELD == "radial" ? "hole_collapse" : "hole_collapse_degree_three"

function alpha_schedule()
    if PAPER_MODE
        alpha_fifth = (2 / 3) * (1 + cospi(95 / 120)) / 2
        alpha_last = (2 / 3) * (1 + cospi(119 / 120)) / 2
        return [2 / 3, 1 / 2, 1 / 3, 1 / 6, alpha_fifth, alpha_last]
    end
    NFRAMES >= 2 || throw(ArgumentError("NFRAMES must be at least 2"))
    ts = range(0, 1; length=NFRAMES)
    alphas = [(2 / 3) * (1 + cospi(t)) / 2 for t in ts]
    alphas[end] = 0.0
    return alphas
end

function radial_grid(alpha, rmax;
                     n_uniform=DRAFT_MODE ? 120 : 520,
                     n_cluster=DRAFT_MODE ? 28 : 120,
                     min_distance=DRAFT_MODE ? 2e-4 : 1e-5,
                     max_distance=5e-2)
    rs = collect(range(0, rmax; length=n_uniform))
    distances = 10.0 .^ range(log10(min_distance), log10(max_distance);
                              length=n_cluster)
    if alpha > 0
        for endpoint in (alpha, 1.0), sign in (-1, 1)
            append!(rs, endpoint .+ sign .* distances)
        end
        filter!(r -> 0 <= r <= rmax &&
                     abs(r - alpha) >= min_distance &&
                     abs(r - 1) >= min_distance, rs)
    else
        # The limiting action is logarithmically singular at the origin.
        append!(rs, distances)
        for sign in (-1, 1)
            append!(rs, 1 .+ sign .* distances)
        end
        filter!(r -> min_distance <= r <= rmax &&
                     abs(r - 1) >= min_distance, rs)
    end
    return sort!(unique(rs))
end

function complete_action(d, s, alpha, r)
    p = q = s
    if r < alpha
        return -fractional_laplacian_constant(d, s) *
               hole_pf_quad(d, s, alpha, 1.0, r, p, q;
                            rtol=DRAFT_MODE ? 2e-7 : 1e-9,
                            maxdepth=DRAFT_MODE ? 24 : 30)
    elseif r > 1
        return -fractional_laplacian_constant(d, s) *
               exterior_pf_quad(d, s, alpha, 1.0, r, p, q;
                                rtol=DRAFT_MODE ? 2e-7 : 1e-9,
                                maxdepth=DRAFT_MODE ? 24 : 30)
    end
    return radial_action_regularized(
        d, s, alpha, 1.0, r, p, q;
        rtol=DRAFT_MODE ? 5e-7 : 2e-8,
        maxdepth=DRAFT_MODE ? 24 : 28,
    )
end

function write_profile(path, alpha, rs, values)
    temporary = path * ".tmp"
    quality = DRAFT_MODE ? "draft" : "full"
    open(temporary, "w") do io
        println(io, "alpha,radius,action,quality")
        for i in eachindex(rs)
            println(io, alpha, ",", rs[i], ",", values[i], ",", quality)
        end
    end
    mv(temporary, path; force=true)
end

function read_profile(path)
    lines = readlines(path)
    first_fields = split(lines[2], ",")
    alpha = parse(Float64, first_fields[1])
    quality = length(first_fields) >= 4 ? first_fields[4] : "legacy"
    rs = Float64[]
    values = Float64[]
    for line in lines[2:end]
        fields = split(line, ",")
        push!(rs, parse(Float64, fields[2]))
        push!(values, parse(Float64, fields[3]))
    end
    return (; alpha, rs, values, quality)
end

function radial_interpolant(rs, values)
    n = length(rs)
    rmax = last(rs)
    function interpolate(r)
        r <= first(rs) && return first(values)
        r >= rmax && return last(values)
        i = clamp(searchsortedlast(rs, r), 1, n - 1)
        t = (r - rs[i]) / (rs[i + 1] - rs[i])
        return (1 - t) * values[i] + t * values[i + 1]
    end
    return interpolate
end

function frame_name(index)
    return "frame_" * lpad(index - 1, 4, '0')
end

function ensure_profiles(alphas, data_dir)
    d, s = profile_dimension(), 0.3
    rmax = sqrt(2) * 1.5
    profiles = Vector{NamedTuple}(undef, length(alphas))
    for (index, alpha) in enumerate(alphas)
        path = joinpath(data_dir, frame_name(index) * ".csv")
        cached = !FORCE_DATA && isfile(path) ? read_profile(path) : nothing
        required_quality = DRAFT_MODE ? "draft" : "full"
        cache_matches = !isnothing(cached) &&
                        cached.quality == required_quality &&
                        isapprox(cached.alpha, alpha; atol=1e-14, rtol=1e-14)
        if !cache_matches
            rs = radial_grid(alpha, rmax)
            values = Vector{Float64}(undef, length(rs))
            Threads.@threads for i in eachindex(rs)
                values[i] = complete_action(d, s, alpha, rs[i])
            end
            write_profile(path, alpha, rs, values)
            profiles[index] = read_profile(path)
        else
            profiles[index] = cached
        end
    end
    return profiles
end

function common_colour_limit(profiles; extent=1.5)
    n = DRAFT_MODE ? 81 : 161
    coords = range(-extent, extent; length=n)
    samples = Float64[]
    sizehint!(samples, length(profiles) * n^2)
    for profile in profiles
        interpolate = radial_interpolant(profile.rs, profile.values)
        for y in coords, x in coords
            value = field_multiplier(x, y) * interpolate(hypot(x, y))
            isfinite(value) && push!(samples, abs(value))
        end
    end
    return quantile(samples, 0.99)
end

function alpha_title(alpha)
    if alpha == 0
        return L"\alpha=0"
    end
    return latexstring("\\alpha=", string(round(alpha; digits=4)))
end

function render_frame(profile, index, png_dir, pdf_dir, colour_limit)
    extent = 1.5
    n = DRAFT_MODE ? 321 : 801
    coords = collect(range(-extent, extent; length=n))
    interpolate = radial_interpolant(profile.rs, profile.values)
    values = Matrix{Float64}(undef, n, n)
    for (j, y) in enumerate(coords), (i, x) in enumerate(coords)
        values[j, i] = field_multiplier(x, y) * interpolate(hypot(x, y))
    end

    theta = range(0, 2pi; length=600)
    show_colourbar = !PAPER_MODE
    show_ylabel = !PAPER_MODE || index in (1, 4)
    panel_size = if DRAFT_MODE
        show_colourbar ? (700, 620) : (590, 620)
    elseif PAPER_MODE && !show_colourbar
        (1180, 1220)
    else
        (1400, 1220)
    end
    plt = heatmap(
        coords, coords, values;
        color=:viridis,
        clims=(-colour_limit, colour_limit),
        colorbar=show_colourbar,
        colorbar_tickfontsize=15,
        xlabel=L"x_1",
        ylabel=show_ylabel ? L"x_2" : "",
        title=PAPER_MODE ? "" : alpha_title(profile.alpha),
        aspect_ratio=:equal,
        xlims=(-extent, extent),
        ylims=(-extent, extent),
        xticks=(-1:1),
        yticks=(-1:1),
        guidefontsize=18,
        tickfontsize=16,
        titlefontsize=18,
        framestyle=:box,
        size=panel_size,
        left_margin=7Plots.mm,
        right_margin=5Plots.mm,
        bottom_margin=8Plots.mm,
        top_margin=4Plots.mm,
    )
    if profile.alpha > 0
        plot!(plt,
            profile.alpha .* cos.(theta),
            profile.alpha .* sin.(theta);
            color=:black, linewidth=2.0, label="")
    end
    plot!(plt, cos.(theta), sin.(theta);
          color=:black, linewidth=2.0, label="")

    basename = frame_name(index)
    savefig(plt, joinpath(png_dir, basename * ".png"))
    savefig(plt, joinpath(pdf_dir, basename * ".pdf"))
    return plt
end

# Standalone colorbar shared by the six paper frames.
function render_paper_colorbar(colour_limit, png_dir, pdf_dir)
    ys = collect(range(-colour_limit, colour_limit; length=256))
    ticks = round.(range(-colour_limit, colour_limit; length=7); sigdigits=2)
    plt = heatmap([0.0], ys, reshape(ys, :, 1);
        color=:viridis, clims=(-colour_limit, colour_limit),
        colorbar=false, legend=false,
        xticks=false, xlims=(-0.5, 0.5),
        yticks=ticks, ymirror=true, ylims=(-colour_limit, colour_limit),
        tickfontsize=26, framestyle=:box, size=(210, 900),
        left_margin=1Plots.mm, right_margin=16Plots.mm,
        top_margin=2Plots.mm, bottom_margin=2Plots.mm)
    savefig(plt, joinpath(png_dir, "colorbar.png"))
    savefig(plt, joinpath(pdf_dir, "colorbar.pdf"))
end

function write_manifest(path, alphas, colour_limit)
    open(path, "w") do io
        println(io, "frame,alpha,colour_limit")
        for (index, alpha) in enumerate(alphas)
            println(io, index - 1, ",", alpha, ",", colour_limit)
        end
    end
end

function make_bounce_gif()
    animation_dir = joinpath(OUTPUT_ROOT, "animation")
    basename = animation_basename()
    source = joinpath(animation_dir, basename * ".gif")
    destination = joinpath(animation_dir, basename * "_bounce.gif")
    isfile(source) || error("Generate $source with MAKE_GIF = true first")

    # Do not duplicate either endpoint at a turn of the loop.
    filter = "[0:v]split[f][r];" *
             "[r]trim=start_frame=1:end_frame=$(NFRAMES - 1)," *
             "reverse,setpts=PTS-STARTPTS[rr];" *
             "[f][rr]concat=n=2:v=1:a=0[seq];" *
             "[seq]split[s0][s1];" *
             "[s0]palettegen=max_colors=256[p];" *
             "[s1][p]paletteuse=dither=sierra2_4a"
    Plots.FFMPEG.ffmpeg_exe(`-y -i $source -filter_complex $filter -loop 0 $destination`)
    println("wrote ", relpath(destination, pwd()))
end

if MAKE_BOUNCE_GIF && !PAPER_MODE && !MAKE_GIF && !DATA_ONLY
    make_bounce_gif()
else
    mode = PAPER_MODE ? "paper" : "animation"
    output_dir = joinpath(OUTPUT_ROOT, mode)
    data_dir = joinpath(output_dir, "data")
    png_dir = joinpath(output_dir, "png")
    pdf_dir = joinpath(output_dir, "pdf")
    mkpath.((data_dir, png_dir, pdf_dir))

    alphas = alpha_schedule()
    profiles = ensure_profiles(alphas, data_dir)
    if !DATA_ONLY
        colour_limit = PAPER_MODE ? PAPER_COLOUR_LIMITS[FIELD] : common_colour_limit(profiles)
        write_manifest(joinpath(output_dir, "manifest.csv"), alphas, colour_limit)
        animation = MAKE_GIF && !PAPER_MODE ? Animation() : nothing
        for (index, profile) in enumerate(profiles)
            plt = render_frame(profile, index, png_dir, pdf_dir, colour_limit)
            !isnothing(animation) && frame(animation, plt)
        end
        PAPER_MODE && render_paper_colorbar(colour_limit, png_dir, pdf_dir)
        if !isnothing(animation)
            gif(animation, joinpath(output_dir, animation_basename() * ".gif"); fps=FPS)
        end

        println("wrote ", relpath(output_dir, pwd()))
    end
end
