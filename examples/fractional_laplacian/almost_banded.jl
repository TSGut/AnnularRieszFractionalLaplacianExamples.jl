# Figure 9. Project the fractional Laplacian onto the annular Jacobi basis and measure band decay.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
const AFL = FractionalLaplacian
using ClassicalOrthogonalPolynomials: Normalized, Jacobi
using FastGaussQuadrature: gaussjacobi
using QuadGK: quadgk
using TOML
using Plots; gr()
default(fontfamily="Computer Modern", titlefontsize=12, guidefontsize=11,
        tickfontsize=9, colorbar_titlefontsize=10)

const OUTDIR = joinpath(@__DIR__, "output")
mkpath(OUTDIR)

# Taylor coefficients (orders 0:K) of a truncated power series product, and of u^p
# by the J.C.P. Miller recurrence.
smul(x, y) = [sum(x[j+1] * y[k-j+1] for j in 0:k) for k in 0:length(x)-1]
function spow(u, p)
    K = length(u) - 1; f = zeros(K + 1); f[1] = u[1]^p
    for k in 1:K
        f[k+1] = sum(((p + 1) * j - k) * u[j+1] * f[k-j+1] for j in 1:k) / (k * u[1])
    end
    return f
end

# Orthonormal radial annular Jacobi trial function g_n(ρ) = W(ρ) π_n(ρ²) and its
# Taylor coefficients about ρ = r (Jacobi(s,s) three-term recurrence on series).
const Γ = AFL.SpecialFunctions.gamma
jacobi_norm(s, n) = sqrt((2n + 2s + 1) * Γ(n + 1) * Γ(n + 2s + 1) / (2^(2s + 1) * Γ(n + s + 1)^2))
function trial(s, a, n)
    C0 = ((1 - a^2) / 2)^(2s + 1)
    P = Normalized(Jacobi(s, s))
    return ρ -> AFL.shell_profile(ρ, a, 1.0, s, s) * P[(2ρ^2 - (a^2 + 1)) / (1 - a^2), n + 1] / sqrt(C0)
end
function trial_taylor(s, a, n, r, K)
    C0 = ((1 - a^2) / 2)^(2s + 1)
    z(c) = (v = zeros(K + 1); v[1:length(c)] .= c; v)
    um = z([r^2 - a^2, 2r, 1.0]); up = z([1 - r^2, -2r, -1.0])
    t = z([(2r^2 - (a^2 + 1)) / (1 - a^2), 4r / (1 - a^2), 2 / (1 - a^2)])
    Pm = z([1.0]); P = n == 0 ? Pm : (s + 1) .* t
    for m in 2:n
        A1 = (2m + 2s - 1) * (2m + 2s) * (2m + 2s - 2)
        A2 = 2 * (m + s - 1)^2 * (2m + 2s)
        D = 2m * (m + 2s) * (2m + 2s - 2)
        Pm, P = P, (A1 .* smul(t, P) .- A2 .* Pm) ./ D
    end
    return jacobi_norm(s, n) / sqrt(C0) .* smul(smul(spow(um, s), spow(up, s)), P)
end

# K(r,ρ)ρ^{d-1} - C|ρ-r|^{-1-2s} near the diagonal from the Gauss connection form,
# with 1-w = (hi-lo)(hi+lo)/hi² formed directly so that it keeps full relative accuracy.
function kernel_minus_singular(d, s, r, ρ, C)
    lo, hi = minmax(r, ρ)
    h = hi - lo
    w = h * (hi + lo) / hi^2
    w > 0.5 && return AFL.radial_kernel_closed(d, s, r, ρ) * ρ^(d - 1) - C * h^(-1 - 2s)
    λ = (d + 2s) / 2
    ϱ = Γ(d / 2) * Γ(-1 - 2s) / (Γ(-s) * Γ(d / 2 - s - 1))
    κ = Γ(d / 2) * Γ(1 + 2s) / (Γ(λ) * Γ(1 + s))
    pre = AFL.surface_area_sphere(d - 1) * hi^(-(d + 2s)) * ρ^(d - 1)
    regular = pre * ϱ * AFL.hyp2f1(λ, s + 1, 2s + 2, w)
    bracket = pre * κ * ((hi + lo) / hi^2)^(-1 - 2s) * AFL.hyp2f1(-s, d / 2 - s - 1, -2s, w) - C
    return regular + h^(-1 - 2s) * bracket
end

# On-support action of the regularised finite part (valid here for s < 1/2). Within
# τ of the diagonal the numerators come from the Taylor series of g_n, avoiding the
# cancellation in g(ρ) - g(r) - g'(r)(ρ - r) that limits a direct evaluation.
function action(d, s, a, r, n; rtol=1e-13, atol=1e-15, K=40)
    b = 1.0
    g = trial(s, a, n)
    c = trial_taylor(s, a, n, r, K)
    τ = (min(r - a, b - r)) / 4          # the series converges for |ρ - r| < min(r-a, b-r)
    gr, gpr = c[1], c[2]
    rem2(h) = evalpoly(h, c[3:end]) * h^2
    C = AFL.diagonal_singularity_constant(d, s)
    function kr(ρ)
        ρ == r && return 0.0
        h = ρ - r
        diff = abs(h) < τ ? -(gpr * h + rem2(h)) : gr - g(ρ)
        return diff * kernel_minus_singular(d, s, r, ρ, C)
    end
    function sr(ρ)
        ρ == r && return 0.0
        h = ρ - r
        num = abs(h) < τ ? -rem2(h) : gr - g(ρ) + gpr * h
        return num / abs(h)^(1 + 2s)
    end
    q(f) = first(quadgk(f, a, r - τ, r, r + τ, b; rtol, atol))
    S = q(kr) + C * q(sr) - C * gpr * AFL.singular_finite_part_A(s, a, b, r)
    tails = AFL.inner_tail_closed(d, s, a, r) + AFL.outer_tail_closed(d, s, b, r)
    return AFL.fractional_laplacian_constant(d, s) * (gr * tails + S)
end

# Galerkin matrix in the orthonormal radial annular Jacobi basis. The action has a
# branch point at ρ = 0, just outside the projection interval for small holes; M = 128
# resolves the projection to about 1e-13 for α = 0.05.
function operator_matrix(d, s, a, N; M=128)
    C0 = ((1 - a^2) / 2)^(2s + 1)
    P = Normalized(Jacobi(s, s))
    tnodes, wnodes = gaussjacobi(M, s, s)
    rnodes = sqrt.(@. a^2 + (1 - a^2) * (tnodes + 1) / 2)
    A = zeros(N + 1, N + 1)
    for n in 0:N
        act = [action(d, s, a, r, n) for r in rnodes]
        for i in 0:N
            A[i+1, n+1] = sqrt(C0) / 2 *
                sum(wnodes[k] * P[tnodes[k], i + 1] * act[k] for k in eachindex(tnodes))
        end
    end
    return A
end

function banddecay(A)
    n = size(A, 1)
    [maximum([abs(A[i, j]) for i in 1:n, j in 1:n if abs(i - j) == k]) for k in 0:n-1]
end

N = 14
cases = [(2, 0.3, 0.5), (2, 0.3, 0.2), (2, 0.3, 0.05)]
datafile = joinpath(OUTDIR, "almost_banded_matrices.toml")
# --replot reuses the saved matrices for changes to plot styling only.
replot = "--replot" in ARGS
mats = Dict{Tuple{Int,Float64,Float64},Matrix{Float64}}()
if replot
    data = TOML.parsefile(datafile)
    (data["degree"] == N && data["dimension"] == 2 && data["order"] == 0.3 &&
     data["radii"] == [a for (_, _, a) in cases]) || error("saved matrix parameters do not match")
    for (d, s, a) in cases
        mats[(d, s, a)] = reshape(data["matrices"][string(a)], N + 1, N + 1)
    end
else
    for (d, s, a) in cases
        mats[(d, s, a)] = operator_matrix(d, s, a, N)
    end
    open(datafile, "w") do io
        TOML.print(io, Dict("degree" => N, "dimension" => 2, "order" => 0.3,
            "radii" => [a for (_, _, a) in cases],
            "matrices" => Dict(string(a) => vec(mats[(d, s, a)]) for (d, s, a) in cases)))
    end
end
# --check-projection repeats the smallest-hole case with 192 nodes (paper: no entry
# changes by more than 2e-13).
if "--check-projection" in ARGS
    d, s, a = last(cases)
    change = maximum(abs, operator_matrix(d, s, a, N; M=192) - mats[(d, s, a)])
    println("alpha = $a: max |A(M=192) - A(M=128)| = ", change)
    change < 2e-13 || error("projection check failed")
end
for (d, s, a) in cases
    A = mats[(d, s, a)]
    asym = maximum(abs, A - transpose(A)) / maximum(abs, A)
    asym < 1e-12 || error("Galerkin matrix failed the symmetry check")
    println("alpha = $a: relative asymmetry ", asym, ", diagonal max ", maximum(abs, A[i, i] for i in 1:N+1))
end

# Supersampling prevents PDF viewers from smoothing matrix cells.
function heat(d, s, a; K=32, cbar=true)
    Z = log10.(abs.(mats[(d,s,a)]) .+ 1e-16)
    Zb = kron(Z, ones(K, K))
    M = N + 1
    xs = [-0.5 + (c - 0.5) * M / size(Zb, 2) for c in 1:size(Zb, 2)]
    ys = [-0.5 + (r - 0.5) * M / size(Zb, 1) for r in 1:size(Zb, 1)]
    p = heatmap(xs, ys, Zb;
        c=:viridis, clims=(-9, 1.5), yflip=true, aspect_ratio=:equal,
        xlims=(-0.5, N+0.5), ylims=(-0.5, N+0.5),
        xlabel="input degree \$n\$", ylabel="output degree \$i\$",
        colorbar=cbar, colorbar_title=cbar ? "\$\\log_{10}|A_{in}|\$" : "",
        size=(cbar ? 500 : 400, 400))
    for k in 0:N-1
        vline!(p, [k + 0.5]; c=:white, lw=0.4, alpha=0.5, label="")
        hline!(p, [k + 0.5]; c=:white, lw=0.4, alpha=0.5, label="")
    end
    return p
end

# Normalised by the largest diagonal entry, as in the Riesz experiment.
pdec = plot(xlabel="off-diagonal distance \$k\$", ylabel="band magnitude / diagonal magnitude",
    xlims=(0, N), yscale=:log10, ylims=(1e-10, 1), yticks=10.0 .^ (-10:2:0),
    guidefontsize=13, tickfontsize=11, legendfontsize=10, framestyle=:box,
    legend=:bottomleft, size=(480, 420))
for (d, s, a) in cases
    dec = banddecay(mats[(d,s,a)])
    minimum(dec) > 1e-10 || error("band maxima approach the resolution of the entries")
    println("alpha = $a: normalised band maxima ", dec ./ dec[1],
            ", successive ratios ", dec[2:end] ./ dec[1:end-1])
    plot!(pdec, 0:N, dec ./ dec[1]; lw=2,
          marker=:circle, ms=3, markerstrokewidth=0, label="\$\\alpha=$a\$")
end
panels = ["a" => heat(2,0.3,0.5; cbar=false), "b" => heat(2,0.3,0.2; cbar=false),
          "c" => heat(2,0.3,0.05; cbar=true), "d" => pdec]
for (tag, p) in panels
    savefig(p, joinpath(OUTDIR, "almost_banded_$tag.pdf"))
    savefig(p, joinpath(OUTDIR, "almost_banded_$tag.png"))
end
println("wrote almost_banded_{a,b,c,d}.{pdf,png}")
