# Figures 16 and 17. Compute the Jacobi matrices, singular values and band decay.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.Riesz
using ClassicalOrthogonalPolynomials: Jacobi, Normalized
using FastGaussQuadrature: gaussjacobi
using LaTeXStrings
using LinearAlgebra: svdvals
using Plots
using Plots.PlotMeasures: mm
using TOML

gr()
default(fontfamily="Computer Modern", titlefontsize=12, guidefontsize=12,
        tickfontsize=10, legendfontsize=10, colorbar_titlefontsize=10)

const OUTDIR = joinpath(@__DIR__, "output")
mkpath(OUTDIR)

function operator_matrix(d, sigma, a, N; M=52, endpoint_exponent=-sigma)
    b = 1.0
    p = q = endpoint_exponent
    scale = ((1 - a^2) / 2)^(2p + 1)
    P = Normalized(Jacobi(p, q))
    qeval(n, t) = P[t, n + 1]
    tmap(u) = (2u - (a^2 + 1)) / (1 - a^2)
    basis(n, u) = qeval(n, tmap(u)) / sqrt(scale)
    weight(rho) = shell_profile(rho, a, b, p, q)
    trial(n) = rho -> weight(rho) * basis(n, rho^2)

    # Use the same Jacobi weight in the projection as in the trial functions.
    nodes, weights = gaussjacobi(M, p, q)
    radii = sqrt.(@. a^2 + (1 - a^2) * (nodes + 1) / 2)
    A = zeros(N + 1, N + 1)
    for n in 0:N
        action = [radial_potential_profile_quad(d, sigma, a, b, r, trial(n);
                                                rtol=3e-8, atol=1e-11,
                                                exponents=(p, q))
                  for r in radii]
        for i in 0:N
            A[i + 1, n + 1] = sqrt(scale) / 2 *
                sum(weights[k] * qeval(i, nodes[k]) * action[k]
                    for k in eachindex(nodes))
        end
    end
    return A
end

function banddecay(A)
    n = size(A, 1)
    [maximum(abs(A[i, j]) for i in 1:n, j in 1:n if abs(i - j) == k)
     for k in 0:(n - 1)]
end

function matrixplot(A)
    N = size(A, 1) - 1
    Z = log10.(abs.(A) .+ 1e-16)
    Z = kron(Z, ones(28, 28))
    p = heatmap(Z; c=:viridis, clims=(-5, 0), yflip=true,
                aspect_ratio=:equal, colorbar=false,
                xlabel="input degree n", ylabel="output degree i",
                xticks=(range(14, size(Z, 2) - 14; length=N + 1), string.(0:N)),
                yticks=(range(14, size(Z, 1) - 14; length=N + 1), string.(0:N)),
                size=(410, 410), framestyle=:box)
    return p
end

function matrixcolorbar()
    levels = collect(range(-5, 0; length=400))
    heatmap([0, 1], levels, hcat(levels, levels); c=:viridis, clims=(-5, 0),
            colorbar=false, xticks=false, xaxis=false, ylabel="",
            size=(145, 430), framestyle=:box, tickfontsize=18,
            left_margin=10mm, right_margin=1mm)
end

N = 14
cases = (0.5, 0.2, 0.05)
datafile = joinpath(OUTDIR, "compact_operator_matrices.toml")
# --replot reuses the saved numerical matrices for changes to plot styling.
# Omit it whenever changing the numerical setup or implementation.
# From the package root:
# julia --project=. examples/riesz/compact_operator.jl --replot
replot = "--replot" in ARGS
matrices = if replot
    data = TOML.parsefile(datafile)
    (data["degree"] == N && data["dimension"] == 2 && data["order"] == 0.3 &&
     get(data, "endpoint_exponent", nothing) == -0.3 &&
     data["radii"] == collect(cases)) || error("saved matrix parameters do not match")
    Dict(a => reshape(data["matrices"][string(a)], N + 1, N + 1) for a in cases)
else
    Dict(a => operator_matrix(2, 0.3, a, N) for a in cases)
end

for a in cases
    A = matrices[a]
    asymmetry = maximum(abs, A - transpose(A)) / maximum(abs, A)
    asymmetry < 5e-7 || error("matrix symmetry check failed for alpha=$a")
end

if !replot
    open(datafile, "w") do io
        TOML.print(io, Dict("degree" => N, "dimension" => 2, "order" => 0.3,
            "endpoint_exponent" => -0.3, "radii" => collect(cases),
            "matrices" => Dict(string(a) => vec(matrices[a]) for a in cases)))
    end
end

for (index, a) in enumerate(cases)
    p = matrixplot(matrices[a])
    savefig(p, joinpath(OUTDIR, "compact_matrix_$(index).pdf"))
    savefig(p, joinpath(OUTDIR, "compact_matrix_$(index).png"))
end
for extension in ("pdf", "png")
    savefig(matrixcolorbar(), joinpath(OUTDIR, "compact_matrix_colorbar.$extension"))
end

ps = plot(yscale=:log10, ylims=(1e-10, 1), yticks=10.0 .^ (-10:2:0),
          xlabel="singular-value index j",
          ylabel=L"\sigma_j(A)/\sigma_0(A)", framestyle=:box,
          legend=false, size=(500, 410))
pb = plot(yscale=:log10, ylims=(1e-10, 1), yticks=10.0 .^ (-10:2:0), xlabel="off-diagonal distance k",
          ylabel="band magnitude / diagonal magnitude", framestyle=:box,
          legend=:bottomleft, size=(500, 410))
for a in cases
    singular = svdvals(matrices[a])
    decay = banddecay(matrices[a])
    plot!(ps, 0:N, singular ./ first(singular); lw=2, marker=:circle, ms=3,
          markerstrokewidth=0, label=latexstring("\\alpha=", a))
    plot!(pb, 0:N, decay ./ first(decay); lw=2, marker=:circle, ms=3,
          markerstrokewidth=0, label=latexstring("\\alpha=", a))
end
for (plot, name) in ((ps, "compact_singular_values"),
                     (pb, "compact_band_decay"))
    savefig(plot, joinpath(OUTDIR, name * ".pdf"))
    savefig(plot, joinpath(OUTDIR, name * ".png"))
end

println("wrote compact-operator figures to $OUTDIR")
