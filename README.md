# AnnularRieszFractionalLaplacianExamples.jl

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25844685-blue)](https://doi.org/10.5281/zenodo.25844685)

Companion Julia examples for the paper:
Timon S. Gutleb, *Fractional Laplacians and Riesz potentials on annuli and spherical shells: explicit formulae and annular Jacobi bases*.

<p align="center">
  <a href="extras/polynomial_tower_animation.jl">
    <img src="extras/output/riesz_polynomial_tower.gif" width="455" alt="Riesz potentials of weighted harmonic polynomials of degrees 0 to 6 on an annulus">
  </a>
</p>

## Installation

Use Julia 1.12.5 to reproduce the paper with the supplied manifest. Clone or download this repository, then run the following command from its root to install the dependencies and run the tests.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

## Files

- Part I — Fractional Laplacians · [Examples](examples/fractional_laplacian/) · [Source](src/fractional_laplacian.jl)
- Part II — Riesz potentials · [Examples](examples/riesz/) · [Source](src/riesz.jl)

[Tests](test/runtests.jl) · [Extras](extras/) · [Hole-collapse animations on Figshare](https://doi.org/10.6084/m9.figshare.34875432.v1)
