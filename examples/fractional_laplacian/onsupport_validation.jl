# Part I. Compare the closed form on the shell with the regularised integral.

using AnnularRieszFractionalLaplacianExamples.FractionalLaplacian

cases = [
    ("d=2, s=0.30", 2, 0.30, 0.5, 0.30, 0.30),
    ("d=3, s=0.40", 3, 0.40, 0.4, 0.70, 0.35),
    ("d=4, s=0.25", 4, 0.25, 0.6, 0.50, 0.40),
    ("d=2, s=0.70", 2, 0.70, 0.5, 0.70, 0.70),
    ("d=5, s=0.60", 5, 0.60, 0.55, 0.90, 0.55),
]
number_of_points = 25
for (label, d, s, a, p, q) in cases
    # Sample the open shell uniformly, leaving out both endpoints.
    spacing = (1 - a) / (number_of_points + 1)
    radii = [a + spacing * i for i in 1:number_of_points]
    errors = map(radii) do r
        closed = radial_action_closed(d, s, a, 1.0, r, p, q; rtol=1e-15)
        reference = radial_action_regularized(d, s, a, 1.0, r, p, q)
        abs(closed - reference) / abs(reference)
    end
    println(label, ": max relative error ", maximum(errors))
end
