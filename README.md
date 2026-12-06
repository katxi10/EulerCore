# EulerCore

A 3D finite-volume solver for the compressible Euler equations, written in Python and accelerated on an AMD GPU.

EulerCore is a personal learning project. The goal is to build a working CFD solver step by step and to understand every part of it: the governing equations, Riemann solvers, high-resolution schemes, and GPU computing.

## Scope

- Compressible Euler equations (inviscid, ideal gas, γ = 1.4)
- Cell-centred finite-volume method on structured grids
- Start simple: 1D → 2D → 3D, Cartesian grids first, curvilinear grids later
- Meshes are generated with libraries (gmsh, meshio), not by a custom mesh generator
- GPU acceleration on an AMD Radeon RX 9070 XT (RDNA4, gfx1201) via ROCm
- Every step is validated against an analytical solution or reference data before moving on

## Principles

- **Correct first, then fast.** Every feature runs as a NumPy reference on the CPU. The GPU version must reproduce it (float64 deviation < 1e-12).
- **One dimension at a time.** A new dimension is only added once the previous one passes its validation cases.
- **GPU-friendly data layout from day one.** Conservative variables are stored as one array `U[nvar, nx, ny, nz]`, and all operations are vectorised (no Python loops over cells).
- **Grid-independent building blocks.** Riemann solvers take face states and a normal vector, `flux(UL, UR, n)`, so they can later be reused on multiblock or unstructured grids.

## Roadmap

| Milestone | Content | Validation |
| --- | --- | --- |
| M0 | Setup, ideal gas relations, Euler flux | prim ↔ cons round trip |
| M1 | 1D linear advection: upwind, Lax-Friedrichs, Lax-Wendroff | Gaussian and square pulse, order of convergence |
| M2 | 1D Euler, first order: Rusanov and HLL flux, exact Riemann solver | Sod shock tube |
| M3 | Better Riemann solvers: HLLC, Roe with entropy fix | Toro test cases 1–5 |
| M4 | Second order: MUSCL reconstruction, limiters, SSP Runge-Kutta | Sod, Shu-Osher, smooth wave (order ≈ 2) |
| M5 | GPU port in 1D: backend switch `xp = numpy / cupy`, benchmarks | GPU result = CPU result |
| M6 | 2D on Cartesian grids | Isentropic vortex, 2D Riemann problem (Lax-Liu config. 3) |
| M7 | 3D on Cartesian grids | Spherical explosion, 3D Sod in each direction |
| M8 | Curvilinear structured grids (gmsh transfinite), metrics, wall and farfield BCs | Freestream preservation, supersonic ramp, subsonic bump |
| M9 | 3D application and GPU optimisation (custom kernels, profiling) | 3D channel with bump vs. 2D solution |
| M10 (outlook) | Meshes from STEP geometry via gmsh/OpenCASCADE, multiblock structured grids | Same result as M8 grids |

## Environment

- **OS:** Windows 11 with WSL2 (Ubuntu 24.04)
- **Editor:** VS Code on Windows with the WSL extension; Python and Claude Code run inside WSL
- **Python:** 3.12
- **CPU stack:** `numpy`, `scipy`, `matplotlib`, `pytest`
- **Mesh and output:** `gmsh`, `meshio`, `pyvista` (`.vts` files, viewed in ParaView)
- **GPU (from M5):** ROCm 7.2.1 in WSL2. The RX 9070 XT is officially supported there. CuPy is tried first because it mirrors the NumPy API; PyTorch-ROCm is the fallback.

Keep the repository inside the WSL file system (`~/`), not under `/mnt/c`, for fast file access.

## Planned layout

```
EulerCore/
├── src/eulercore/     # solver package (gas, grid, reconstruction, riemann, boundary, timestepping, solver, io)
├── cases/             # one script per validation case
├── tests/             # pytest unit and regression tests
└── docs/notes/        # theory notes per milestone
```

## References

- E. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed., Springer, 2009
- R. J. LeVeque, *Finite Volume Methods for Hyperbolic Problems*, Cambridge University Press, 2002
- J. Blazek, *Computational Fluid Dynamics: Principles and Applications*, 3rd ed., Elsevier, 2015
- C. Hirsch, *Numerical Computation of Internal and External Flows*, Vol. 1, 2nd ed., 2007

## Status

Planning done, starting with M0. The detailed work plan is in [docs/PLAN.md](docs/PLAN.md).
