# EulerCore

A finite-volume solver for the incompressible Euler equations, written in Python and built up step by step from 1D to 2D to 3D.

EulerCore is a personal learning project. The goal is to understand every part of a simple CFD solver: convective fluxes, the pressure Poisson equation, the projection method and its validation.

## Equations

Incompressible, inviscid flow with constant density:

```
∂u/∂t + (u·∇)u = −∇p/ρ
∇·u = 0
```

## Scope

- Finite-volume method on uniform Cartesian grids, staggered (MAC) arrangement from 2D on
- Projection method (Chorin) for pressure-velocity coupling
- General enough for simple flows: periodic domains, slip walls, inflow/outflow
- 1D → 2D → 3D, one branch per dimension (`dim-1d`, `dim-2d`, `dim-3d`), merged into `main` when validated
- Later, maybe: viscous term, GPU acceleration (AMD RX 9070 XT via ROCm), compressible Euler

In 1D, incompressibility forces the velocity to be uniform in space, so the 1D phase builds and tests the pieces needed later: convection, a Poisson solver and the projection step.

## Roadmap

| Step | Content | Validation |
| --- | --- | --- |
| 1D-0 | Setup, package skeleton, 1D grid | grid tests |
| 1D-1 | Linear advection: upwind, central, limited second order | Gaussian / square pulse, order of convergence |
| 1D-2 | Inviscid Burgers equation (nonlinear convection) | characteristics, shock speed |
| 1D-3 | 1D Poisson solver (direct, Jacobi, Gauss-Seidel) | manufactured solution |
| 1D-4 | 1D projection, pressure-driven pipe | exact solution |
| 2D-1 | Staggered MAC grid, discrete operators | manufactured fields, div(grad) = Laplacian |
| 2D-2 | Pressure Poisson solver (sparse, CG, FFT) | manufactured solution |
| 2D-3 | Projection method, periodic domain | Taylor-Green vortex, double shear layer |
| 2D-4 | Boundary conditions: slip wall, inflow, outflow | uniform channel flow, mass balance |
| 2D-5/6 | Optional: viscous term, obstacles | lid-driven cavity (Ghia et al.) |
| 3D-1 | 3D MAC grid, operators, Poisson solver | manufactured solution |
| 3D-2 | 3D solver | ABC flow, 3D Taylor-Green vortex |
| 3D-3 | Performance, optional GPU | CPU = GPU |

Details for every step (theory, tasks, validation) are in [docs/PLAN.md](docs/PLAN.md).

## Environment

- Windows 11, VS Code with the WSL extension; Python and Claude Code run in WSL2 (Ubuntu 24.04)
- Python 3.12; `numpy`, `scipy`, `matplotlib`, `pytest`; `pyvista` for 3D output (ParaView)

Keep the repository inside the WSL file system (`~/`), not under `/mnt/c`, for fast file access.

## Layout

```
EulerCore/
├── src/eulercore/     # solver package
├── cases/             # one script per validation case
├── tests/             # pytest unit and validation tests
└── docs/              # PLAN.md and theory notes
```

## References

- J. H. Ferziger, M. Perić, R. L. Street, *Computational Methods for Fluid Dynamics*, 4th ed., Springer, 2020
- F. Moukalled, L. Mangani, M. Darwish, *The Finite Volume Method in Computational Fluid Dynamics*, Springer, 2016
- R. J. LeVeque, *Finite Volume Methods for Hyperbolic Problems*, Cambridge University Press, 2002

## Status

Step 1D-0 in progress on branch `dim-1d`.
