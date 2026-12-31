# Figure 8. Check the higher-order continuation against the difference of two ball actions.

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian
using Gamma: gamma
using LaTeXStrings
using Plots

gr()
default(fontfamily="Computer Modern", titlefontsize=15, guidefontsize=14,
        tickfontsize=13, legendfontsize=12)

outdir = joinpath(@__DIR__, "output")
mkpath(outdir)

dkk_eigenvalue(d, s, ell, n) =
    4.0^s * gamma(1 + s + n) * gamma(d / 2 + ell + s + n) /
    (gamma(n + 1) * gamma(d / 2 + ell + n))

function ball_limit_error(d, s, alpha)
    limit = dkk_eigenvalue(d, s, 0, 0)
    value = radial_action_closed(d, s, alpha, 1.0, 0.8, 0.0, s)
    abs(value - limit) / abs(limit)
end

d, a, r, p, q = 2, 0.5, 0.8, 3.0, 3.0
orders = filter(s -> abs(s - round(s)) > 1e-6,
                collect(range(1.05, 2.95; step=0.05)))
actions = [radial_action_closed(d, s, a, 1.0, r, p, q) for s in orders]
half_orders = [1.5, 2.5]
half_values = [radial_action_closed(d, s, a, 1.0, r, p, q) for s in half_orders]

# Independent reference: with integer endpoint exponents the difference-of-balls
# formula (Theorem thm:polynomialshell) applies at every order of the sweep.
balls_error(s, value) =
    abs(value - polynomial_shell_action(d, s, a, r, Int(p), Int(q))) / abs(value)
sweep_errors = [balls_error(s, v) for (s, v) in zip(orders, actions)]
half_errors = [balls_error(s, v) for (s, v) in zip(half_orders, half_values)]
local_value = local_power_laplacian(d, 2, a, 1.0, r, p, q)
println("difference-of-balls vs closed form over the sweep: max relative error ",
        maximum(sweep_errors), ", median ", sort(sweep_errors)[cld(end, 2)])
println("difference-of-balls vs Cauchy values at s = 3/2, 5/2: ", half_errors)
println("difference-of-balls vs local Delta^2 u at s = 2: ", balls_error(2.0, local_value))

continuity = plot(yscale=:log10, xlabel="fractional order s",
    ylabel=L"radial action $(-\Delta)^s u(r)$", legend=:topleft,
    grid=:both, size=(680, 540), left_margin=8Plots.mm, right_margin=4Plots.mm,
    bottom_margin=8Plots.mm, top_margin=4Plots.mm)
vline!(continuity, [2.0]; color=:gray55, linestyle=:dot, linewidth=1.2, label="")
plot!(continuity, orders, actions; color="#2C9B6B", linewidth=1.8,
      marker=:circle, markersize=3, markerstrokewidth=0, label="closed form")
scatter!(continuity, half_orders, half_values; marker=:star5, markersize=8,
         color=:black, markerstrokewidth=0,
         label=L"removable orders $s=3/2,\ 5/2$ (Cauchy)")
scatter!(continuity, [2.0], [local_power_laplacian(d, 2, a, 1.0, r, p, q)];
         marker=:diamond, markersize=7, color="#C44E52", markerstrokewidth=0,
         label=L"integer $s=2$: local $\Delta^2u$")

ball_orders = filter(s -> abs(s - round(s)) > 1e-6,
                     collect(range(1.2, 2.8; step=0.05)))
alphas = (0.1, 0.03, 0.01)
colors = ("#7570B3", "#D95F02", "#1F78B4")
ball_limit = plot(yscale=:log10, ylims=(1e-5, 1e-1),
    yticks=10.0 .^ (-5:1:-1), xlabel="fractional order s",
    ylabel="ball-limit relative error", legend=:topright, grid=:both,
    size=(680, 540), left_margin=8Plots.mm, right_margin=4Plots.mm,
    bottom_margin=8Plots.mm, top_margin=4Plots.mm)
for (alpha, color) in zip(alphas, colors)
    plot!(ball_limit, ball_orders, [ball_limit_error(d, s, alpha) for s in ball_orders];
          color, marker=:circle, markersize=3, markerstrokewidth=0,
          linewidth=1.6, label=L"\alpha = %$alpha")
end

for (figure, name) in ((continuity, "higher_order_continuity"),
                       (ball_limit, "higher_order_ball_limit"))
    savefig(figure, joinpath(outdir, name * ".pdf"))
    savefig(figure, joinpath(outdir, name * ".png"))
end
