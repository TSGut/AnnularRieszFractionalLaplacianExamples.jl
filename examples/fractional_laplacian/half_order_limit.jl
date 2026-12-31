# Part I. Check the removable limit at s = 1/2.

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian

function closed_action(d, s, a, r, p, q)
    abs(s - 0.5) <= 1e-12 ?
        radial_action_closed_half(d, a, 1.0, r, p, q) :
        radial_action_closed(d, s, a, 1.0, r, p, q)
end

# Extrapolate the logarithmically subtracted integral to zero cutoff using a quartic fit.
function half_order_pv_reference(d, a, r, p, q)
    initial_delta = min(r - a, 1 - r) / 8
    deltas = [initial_delta * 2.0^(-j) for j in 0:8]
    values = [self_energy_pv_cutoff_logsub(d, 0.5, a, 1.0, r, p, q, delta;
                                           rtol=1e-10, maxdepth=36)
              for delta in deltas]
    matrix = hcat(ones(length(deltas)), deltas, deltas .^ 2,
                  deltas .^ 3, deltas .^ 4)
    self_energy = (matrix \ values)[1]
    profile = shell_profile(r, a, 1.0, p, q)
    tails = inner_tail_closed(d, 0.5, a, r) + outer_tail_closed(d, 0.5, 1.0, r)
    fractional_laplacian_constant(d, 0.5) * (profile * tails + self_energy)
end

cases = [
    ("d=2, α=0.5, r=0.8", 2, 0.5, 0.8, 0.3, 0.3),
    ("d=4, α=0.6, r=0.85", 4, 0.6, 0.85, 0.5, 0.4),
]
orders = collect(range(0.40, 0.60; length=21))
half_index = argmin(abs.(orders .- 0.5))

regularized_reference(d, s, a, r, p, q) =
    radial_action_regularized(d, s, a, 1.0, r, p, q)
pv_reference(d, s, a, r, p, q) = abs(s - 0.5) < 1e-6 ?
    half_order_pv_reference(d, a, r, p, q) :
    radial_action_pv_extrapolated(d, s, a, 1.0, r, p, q;
                                  nlevels=9, rtol=1e-10)

function compare_orders(name, reference)
    for (label, d, a, r, p, q) in cases
        errors = map(orders) do s
            closed = closed_action(d, s, a, r, p, q)
            direct = reference(d, s, a, r, p, q)
            abs(closed - direct) / abs(direct)
        end
        println(name, " ", label, ": max relative error ", maximum(errors),
                ", at s=1/2 ", errors[half_index])
    end
end

compare_orders("regularised", regularized_reference)
compare_orders("extrapolated PV", pv_reference)
