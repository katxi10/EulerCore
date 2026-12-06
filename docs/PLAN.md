# EulerCore – Work plan

Single source of truth for the project plan. Update the status table when a step is finished or the plan changes.

## Scope

- **Incompressible Euler equations** (inviscid, constant density):
  ∂u/∂t + (u·∇)u = −∇p/ρ,  ∇·u = 0
- Finite-volume method on **uniform Cartesian grids**, staggered (MAC) arrangement from 2D on
- General enough for simple flows: periodic domains, slip walls, inflow/outflow
- Order: **1D → 2D → 3D**, each dimension on its own branch, merged into `main` when validated
- Later, maybe: viscous term (Navier-Stokes), GPU acceleration, compressible Euler, curvilinear grids

## Why 1D is a building-block phase

In 1D, incompressibility ∂u/∂x = 0 forces u to be constant in space: u = u(t). The pressure can only accelerate the whole column, du/dt = −(p_out − p_in)/(ρL). There is no "flow" to compute. 1D is therefore used to build and test the pieces that 2D and 3D need:

1. the convective term (linear advection, then the nonlinear Burgers term u ∂u/∂x)
2. a Poisson solver (the pressure equation)
3. the projection step (make a velocity field divergence-free)

## Branches

| Branch | Content | Merged into `main` when |
| --- | --- | --- |
| `dim-1d` | steps 1D-0 to 1D-4 | all 1D validation tests pass |
| `dim-2d` | steps 2D-1 to 2D-4 (2D-5, 2D-6 optional) | all 2D validation tests pass |
| `dim-3d` | steps 3D-1 to 3D-3 | all 3D validation tests pass |

`dim-2d` is created from `main` after `dim-1d` is merged, `dim-3d` after `dim-2d`. Small steps can be committed directly on the dimension branch; a pull request from the branch into `main` closes the phase.

## Status

| Step | Topic | Branch | Status |
| --- | --- | --- | --- |
| 1D-0 | Setup, package skeleton, 1D grid | `dim-1d` | done |
| 1D-1 | Linear advection | `dim-1d` | done |
| 1D-2 | Inviscid Burgers equation | `dim-1d` | done |
| 1D-3 | 1D Poisson solver | `dim-1d` | done |
| 1D-4 | 1D projection and incompressible toy problem | `dim-1d` | done |
| 2D-1 | Staggered MAC grid and discrete operators | `dim-2d` | done |
| 2D-2 | Pressure Poisson solver in 2D | `dim-2d` | in progress |
| 2D-3 | Projection method (Chorin), periodic domain | `dim-2d` | open |
| 2D-4 | Boundary conditions: slip walls, inflow, outflow | `dim-2d` | open |
| 2D-5 | Optional: viscous term (Navier-Stokes) | `dim-2d` | open |
| 2D-6 | Optional: obstacles as blocked cells | `dim-2d` | open |
| 3D-1 | 3D MAC grid, operators, Poisson solver | `dim-3d` | open |
| 3D-2 | 3D solver and validation | `dim-3d` | open |
| 3D-3 | Performance and optional GPU | `dim-3d` | open |

## Steps

### 1D-0 – Setup and 1D grid
- **Goal:** working environment and a `Grid1D` object.
- **Theory:** cell-centred finite volumes: cell averages, faces, ghost cells; what "conservative" means discretely.
- **Steps:**
  1. Package skeleton, `pyproject.toml`, backend switch `xp` (already on `m0-setup`, carried over to `dim-1d`).
  2. `grid.py`: `Grid1D` with cell centres, face positions, Δx, number of ghost cells.
  3. First tests.
- **Validation:** grid geometry tests (face/centre positions, sum of cell widths = domain length).

### 1D-1 – Linear advection
- **Goal:** discretise a convective term ∂φ/∂t + a ∂φ/∂x = 0 in finite-volume form.
- **Theory:** face fluxes F_{i+½}; upwind vs. central vs. QUICK; CFL condition; numerical diffusion vs. dispersion (modified equation); TVD limiters (minmod, van Leer) as a fix for oscillations; explicit Euler vs. RK2/RK3.
- **Steps:**
  1. Periodic boundary via ghost cells.
  2. Upwind, central and a limited second-order scheme, exchangeable.
  3. L1 error and convergence study (N = 50 … 400).
- **Validation:** Gaussian and square pulse after one period; observed order ≈ 1 (upwind) and ≈ 2 (smooth pulse, second order); no overshoots with limiter.
- **Notes (done):** `cases/advection_1d.py`, `tests/test_advection.py`. Convergence study uses a Gaussian with σ = 0.1 and N = 50 … 800: with σ = 0.05 upwind stays pre-asymptotic (order ≈ 0.5). Observed orders at N = 800: upwind 0.92, central 2.00, QUICK 2.01, MUSCL minmod 1.84, van Leer 1.96. Details in `docs/notes/1d1_linear_advection.md`.

### 1D-2 – Inviscid Burgers equation
- **Goal:** the nonlinear convective term, the 1D analogue of (u·∇)u.
- **Theory:** ∂u/∂t + ∂(u²/2)/∂x = 0; characteristics; wave steepening and shock formation; why the conservative form matters (correct shock speed); Godunov / Rusanov flux; time step from max|u|.
- **Steps:**
  1. Conservative flux u²/2 with an upwind-type face flux.
  2. Sine wave until and after breaking; Riemann problems (shock, rarefaction).
- **Validation:** before breaking: exact solution from characteristics (order ≈ 1 / 2); shock speed = (uL + uR)/2.
- **Notes (done):** `cases/burgers_1d.py`, `tests/test_burgers.py`. Fluxes: Godunov, Rusanov, Roe/Murman (no entropy fix, shown to keep an expansion shock). Exact cell averages also after breaking (`burgers_exact.py`); u0 = 0.5 + sin(2πx) so the shock moves. Orders before breaking: 0.99 (1st order), 1.93 (minmod), 2.05 (van Leer). With shocks only L1 bounds, since the observed order scatters with the sub-cell shock position. Non-conservative form gives a wrong, grid-independent shock speed. Shared FV right-hand side in `fv.py`. Details in `docs/notes/1d2_burgers.md`.

### 1D-3 – 1D Poisson solver
- **Goal:** solve d²p/dx² = f, the core of every incompressible solver.
- **Theory:** finite-volume discretisation of the Laplacian (three-point stencil); Dirichlet and Neumann boundaries; pure Neumann problem: solvability condition ∫f = 0 and the free constant in p; sparse matrices (`scipy.sparse`), direct solve vs. iterative (Jacobi, Gauss-Seidel, CG).
- **Steps:**
  1. Assemble the matrix with `scipy.sparse`, solve directly.
  2. Implement Jacobi and Gauss-Seidel yourself to see convergence rates.
  3. Pure Neumann case with fixed reference pressure.
- **Validation:** manufactured solution (e.g. p = sin(πx)), order ≈ 2; iteration count vs. N for the iterative solvers.
- **Notes (done):** `src/eulercore/poisson.py` (`solve_poisson(rhs, grid, bc, method)` with direct, Jacobi, red-black Gauss-Seidel, SOR, CG; matrix-free operator via ghost cells, boundary values lifted to the rhs), `cases/poisson_1d.py`, `tests/test_poisson.py`. Order 2.00 for all boundary conditions up to N = 512. Iterations to 1e-8 at N = 128: Jacobi 43 765, GS 22 425, SOR 420, CG 128. Plain Jacobi does not converge for pure Neumann (checkerboard mode, eigenvalue −1); damped Jacobi does. Details in `docs/notes/1d3_poisson.md`.

### 1D-4 – 1D projection and incompressible toy problem
- **Goal:** understand the projection step before it is needed in 2D.
- **Theory:** Helmholtz decomposition; projection: u = u* − Δt ∇p/ρ with ∇²p = ρ ∇·u*/Δt; on a staggered 1D grid this makes u uniform; pressure as a Lagrange multiplier for ∇·u = 0.
- **Steps:**
  1. 1D staggered arrangement: u on faces, p in cells.
  2. Project a non-uniform u* and check that the result is uniform and equal to the mean flux.
  3. Toy problem: pipe with prescribed pressure difference, du/dt = −Δp/(ρL).
- **Validation:** projected u uniform to machine precision; u(t) matches the exact linear growth.
- **Notes (done):** `src/eulercore/projection.py` (staggered `divergence`, `gradient`, `convection`, `project`, `solve_incompressible_1d`; flow BCs velocity / pressure / periodic mapped to Poisson BCs), `cases/projection_1d.py`, `tests/test_projection.py`. div(grad) equals the Poisson Laplacian to 1e-15; projected fields uniform and divergence-free to ~1e-14 (direct). Pu* is the mean (periodic), the trapezoidal mean minus Δt Δp/(ρL) (pressure | pressure) or the prescribed velocity. Pipe: U(t) exact to 1e-16, pressure linear. The initial projection must use homogeneous pressure values. Details in `docs/notes/1d4_projection.md`.
- **1D phase complete:** all 1D validation tests pass; next is the pull request `dim-1d` → `main`, then `dim-2d` from `main`.

### 2D-1 – Staggered MAC grid and discrete operators
- **Goal:** data layout and operators for 2D incompressible flow.
- **Theory:** MAC grid (Harlow & Welch): u on x-faces, v on y-faces, p in cells; why staggering avoids checkerboard pressure; discrete divergence, gradient and Laplacian; discrete identity div(grad p) = Laplacian p.
- **Steps:**
  1. `Grid2D`, arrays `u[nx+1, ny]`, `v[nx, ny+1]`, `p[nx, ny]` (plus ghost layers).
  2. `divergence`, `gradient`, `laplacian` as vectorised `xp` operations.
- **Validation:** operators exact on linear fields, order 2 on smooth manufactured fields; div(grad) equals the Laplacian matrix to machine precision.
- **Notes (done):** `Grid2D` in `grid.py` (two `Grid1D`, all arrays with ghost layers), operators in `mac2d.py`, `cases/mac_operators_2d.py`, `tests/test_mac2d.py`. D G = L = Kronecker sum of the 1D matrices to 1e-13; G = −Dᵀ; orders 2.00 up to N = 256. Periodic null space: 1 mode (MAC) vs. 4 (collocated, checkerboards). Details in `docs/notes/2d1_mac_grid.md`.

### 2D-2 – Pressure Poisson solver in 2D
- **Goal:** fast and robust pressure solve.
- **Theory:** five-point Laplacian as a sparse matrix; direct sparse LU vs. CG (symmetric positive (semi-)definite); FFT solver for periodic domains; cost scaling with N.
- **Steps:**
  1. Sparse matrix + direct solve; CG from `scipy.sparse.linalg`.
  2. FFT solver for the periodic case.
- **Validation:** manufactured solution, order ≈ 2; all solvers agree; timing table vs. grid size.

### 2D-3 – Projection method (Chorin), periodic domain
- **Goal:** first real incompressible flow.
- **Theory:** fractional step: predictor u* = uⁿ − Δt (u·∇)u, Poisson for p, corrector; convective term on the MAC grid (interpolation of velocities to faces); central (energy-conserving) vs. upwind (dissipative) convection; RK time stepping; CFL in 2D; kinetic energy as a diagnostic (exactly conserved by inviscid Euler).
- **Steps:**
  1. Convective term on the MAC grid, central and upwind.
  2. Time loop: predictor, Poisson, corrector.
  3. Diagnostics: max |∇·u|, kinetic energy, plots.
- **Validation:** Taylor-Green vortex (steady solution of the inviscid Euler equations; any change of kinetic energy is numerical dissipation); ∇·u at machine precision after every step; double shear layer (Bell, Colella & Glaz 1989), qualitative vs. literature.

### 2D-4 – Boundary conditions
- **Goal:** flows in channels and boxes, not only periodic domains.
- **Theory:** slip wall (zero normal velocity, ∂p/∂n = 0); inflow (prescribed velocity); outflow (zero gradient for velocity, reference pressure); compatibility: total inflow = total outflow; how boundary conditions enter the Poisson equation.
- **Steps:**
  1. Boundary-condition objects per side (periodic, slip wall, inflow, outflow).
  2. Channel with uniform inflow.
- **Validation:** uniform channel flow stays uniform; global mass balance to machine precision; Kelvin-Helmholtz shear layer in a channel (qualitative).

### 2D-5 – Optional: viscous term (Navier-Stokes)
- **Goal:** extend to simple viscous flows.
- **Theory:** ν∇²u on the MAC grid; explicit diffusion limit Δt ≤ Δx²/(4ν); Reynolds number.
- **Validation:** lid-driven cavity at Re = 100 and 1000 vs. Ghia, Ghia & Shin (1982); decaying Taylor-Green vortex (exact exponential decay).

### 2D-6 – Optional: obstacles as blocked cells
- **Goal:** flow around simple bodies without a body-fitted mesh.
- **Theory:** masked (blocked) cells with zero normal velocity on their faces; staircase geometry and its error.
- **Validation:** flow around a square in a channel (qualitative); with 2D-5, vortex shedding behind a square (Strouhal number vs. literature).

### 3D-1 – 3D MAC grid, operators, Poisson solver
- **Goal:** extend data layout and operators to 3D.
- **Theory:** seven-point Laplacian; memory and solver cost in 3D (direct solvers become too expensive, CG with preconditioner or FFT; optional multigrid via `pyamg`).
- **Steps:**
  1. `Grid3D`, arrays `u`, `v`, `w`, `p`; operators written dimension-generic where possible.
  2. Poisson solve with preconditioned CG and FFT.
- **Validation:** manufactured solution, order ≈ 2; solver timing for 32³ … 128³.

### 3D-2 – 3D solver and validation
- **Goal:** the complete 3D incompressible Euler solver.
- **Steps:**
  1. Convective term and projection in 3D.
  2. Output as `.vts` for ParaView (`pyvista`).
- **Validation:** ABC flow (Arnold-Beltrami-Childress, steady Euler solution); 3D Taylor-Green vortex (Brachet et al. 1983): kinetic energy conserved by the central scheme until the grid can no longer resolve the cascade.

### 3D-3 – Performance and optional GPU
- **Goal:** larger 3D grids in reasonable time.
- **Theory:** where the time goes (Poisson solve dominates); vectorisation; GPU: CuPy or PyTorch in WSL2 with ROCm 7.2.1, CG or FFT on the GPU; float32 vs. float64.
- **Validation:** GPU result = CPU result (float64, deviation < 1e-12); speed-up table vs. grid size.

## Outlook (not planned yet)

- Compressible Euler equations (shock tube, Riemann solvers, MUSCL; the earlier compressible plan).
- Curvilinear and multiblock grids, meshes from STEP geometry via gmsh/OpenCASCADE.

## Environment

- Windows 11, VS Code with the WSL extension; Python and Claude Code run in WSL2 (Ubuntu 24.04).
- Python 3.12; numpy, scipy, matplotlib, pytest; pyvista for 3D output (ParaView); later optionally cupy or torch.

## Validation cases

| Case | Step | Reference | Checks |
| --- | --- | --- | --- |
| Gaussian / square pulse | 1D-1 | exact (shifted initial state) | order, diffusion/dispersion, overshoots |
| Burgers sine wave, Riemann problems | 1D-2 | characteristics, shock speed | nonlinear convection, conservation |
| Manufactured Poisson solution | 1D-3, 2D-2, 3D-1 | exact | order 2, solver agreement |
| 1D projection, pressure-driven pipe | 1D-4 | exact | projection, du/dt = −Δp/(ρL) |
| Taylor-Green vortex (inviscid) | 2D-3 | steady exact solution | numerical dissipation, ∇·u = 0 |
| Double shear layer | 2D-3 | Bell, Colella & Glaz (1989) | roll-up, robustness |
| Uniform channel flow | 2D-4 | exact | boundary conditions, mass balance |
| Lid-driven cavity (optional) | 2D-5 | Ghia, Ghia & Shin (1982) | viscous term |
| ABC flow | 3D-2 | steady exact solution | 3D operators |
| 3D Taylor-Green vortex | 3D-2 | Brachet et al. (1983) | kinetic energy behaviour |

## References

- J. H. Ferziger, M. Perić, R. L. Street, *Computational Methods for Fluid Dynamics*, 4th ed., Springer, 2020 (main reference: FVM, staggered grids, pressure solvers)
- F. Moukalled, L. Mangani, M. Darwish, *The Finite Volume Method in Computational Fluid Dynamics*, Springer, 2016 (FVM with OpenFOAM perspective)
- R. J. LeVeque, *Finite Volume Methods for Hyperbolic Problems*, Cambridge University Press, 2002 (advection, Burgers, limiters)
- F. H. Harlow, J. E. Welch, Phys. Fluids 8, 1965 (MAC grid)
- A. J. Chorin, Math. Comp. 22, 1968 (projection method)
- J. B. Bell, P. Colella, H. M. Glaz, J. Comput. Phys. 85, 1989 (double shear layer)
- U. Ghia, K. N. Ghia, C. T. Shin, J. Comput. Phys. 48, 1982 (lid-driven cavity)
- M. E. Brachet et al., J. Fluid Mech. 130, 1983 (Taylor-Green vortex)
