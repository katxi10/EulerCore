# EulerCore – Work plan

Single source of truth for the project plan. Update the status table when a milestone is finished or the plan changes.

## Status

| Milestone | Topic | Status |
| --- | --- | --- |
| M0 | Setup and equations | in progress |
| M1 | 1D linear advection | open |
| M2 | 1D Euler, first order (Sod) | open |
| M3 | Better Riemann solvers (HLLC, Roe) | open |
| M4 | Second order (MUSCL, SSP-RK) | open |
| M5 | GPU port in 1D | open |
| M6 | 2D Cartesian | open |
| M7 | 3D Cartesian | open |
| M8 | Curvilinear structured grids | open |
| M9 | 3D application and GPU optimisation | open |
| M10 | Outlook: meshes from STEP geometry | open |

## Principles

- Correct first, then fast: NumPy on the CPU is the reference, the GPU must reproduce it.
- One dimension at a time: 1D → 2D → 3D, each with a convergence study.
- Structured grids, cell-centred FVM: Cartesian first, then curvilinear.
- Meshes from libraries (gmsh, meshio); the solver only reads node coordinates (i, j, k).
- The owner writes the core algorithms; Claude Code explains and reviews.
- GPU-friendly data layout from the start: `U[nvar, nx, ny, nz]`, vectorised.

Phases: 1D foundations (M0–M4, CPU) → GPU port (M5) → multi-dimensional (M6–M7) → curvilinear and 3D (M8–M9) → STEP import (M10). Each phase ends with a gate: the next one starts only when its validation cases pass.

## Milestones

### M0 – Setup and equations
- **Goal:** working environment; Euler equations in conservative form as a data structure in code.
- **Theory:** conservation form ∂U/∂t + ∇·F(U) = 0; conservative vs. primitive variables; ideal gas (γ = 1.4); hyperbolicity, eigenvalues u − c, u, u + c.
- **Steps:**
  1. Python environment in WSL2, repository skeleton (`pyproject.toml`, `src/eulercore/`, `tests/`).
  2. `gas.py`: `prim_to_cons`, `cons_to_prim`, `sound_speed`, `euler_flux_1d`.
  3. Set up pytest, first test.
- **Validation:** round trip prim → cons → prim to machine precision; flux of a gas at rest = (0, p, 0).

### M1 – Linear advection in 1D
- **Goal:** understand the FVM framework (cell averages, face fluxes, ghost cells) on the simplest hyperbolic equation.
- **Theory:** FVM update U_i^{n+1} = U_i^n − Δt/Δx (F_{i+½} − F_{i−½}); CFL condition; upwind, Lax-Friedrichs, Lax-Wendroff; modified equation, numerical diffusion vs. dispersion; Godunov's theorem.
- **Steps:**
  1. Grid, ghost cells, periodic boundary condition.
  2. Implement and compare the three schemes.
  3. L1 error norm and convergence study (N = 50, 100, 200, 400).
- **Validation:** Gaussian and square pulse after one period; observed order ≈ 1 (upwind) and ≈ 2 (Lax-Wendroff, smooth pulse); oscillations at the square pulse with Lax-Wendroff.

### M2 – 1D Euler, first order (Sod shock tube)
- **Goal:** a complete Godunov-type solver for a nonlinear system.
- **Theory:** Riemann problem and wave structure (rarefaction, contact, shock); Rankine-Hugoniot; approximate Riemann solvers Rusanov and HLL; time step from max(|u| + c).
- **Steps:**
  1. Exact Riemann solver after Toro ch. 4 as reference (Newton iteration for p*).
  2. Rusanov and HLL flux, transmissive boundaries, adaptive Δt.
  3. Plot ρ, u, p, e against the exact solution at t = 0.2.
- **Validation:** Sod problem; L1 error decreases roughly with N^−½ to N^−1 (discontinuities limit the order).

### M3 – Better Riemann solvers
- **Goal:** understand why HLLC and Roe resolve contact discontinuities more sharply.
- **Theory:** HLLC (restoring the contact wave); Roe linearisation, Roe averages; Harten entropy fix; carbuncle phenomenon as an outlook to 2D.
- **Steps:**
  1. Implement HLLC and Roe with the common interface `flux(UL, UR, n) -> F`.
  2. Run Toro tests 1–5 for all four fluxes.
- **Validation:** Toro tests incl. 123 problem (near vacuum) and strong shock; Roe without entropy fix shows the expansion shock in test 1.

### M4 – Second order: MUSCL and Runge-Kutta
- **Goal:** high order in smooth regions, no oscillations at shocks.
- **Theory:** MUSCL reconstruction; TVD and limiters (minmod, van Leer, superbee); reconstruction in primitive vs. characteristic variables; SSP-RK2/RK3 (Shu-Osher).
- **Steps:**
  1. `reconstruction.py` with exchangeable limiter.
  2. SSP-RK2 and RK3 in `timestepping.py`.
  3. Convergence study on a smooth solution.
- **Validation:** Sod and Shu-Osher problem; smooth density wave with order ≈ 2.

### M5 – GPU port in 1D
- **Goal:** write backend-independent Python code and see where GPU time really goes.
- **Theory:** SIMT model; memory bandwidth as the limit for FVM (low arithmetic intensity); avoid host-device transfers; kernel launch overhead; float32 vs. float64 (consumer RDNA has much lower FP64 throughput).
- **Steps:**
  1. Install ROCm 7.2.1 in WSL2 and the backend (CuPy first, PyTorch-ROCm as fallback); `backend.py` with `xp`.
  2. Switch all modules to `xp`; no `.item()` calls in the loop except for Δt.
  3. Benchmark CPU vs. GPU for N = 10^3 … 10^7 cells, float32 and float64.
- **Validation:** GPU result = CPU result (float64, deviation < 1e-12); speed-up curve shows from which size the GPU wins.

### M6 – 2D on Cartesian grids
- **Goal:** from 1D to 2D: fluxes in x and y, residual as a sum.
- **Theory:** unsplit methods vs. dimensional splitting (Strang); rotational invariance (1D Riemann solver in normal direction); 2D CFL; carbuncle with Roe/HLLC.
- **Steps:**
  1. Extend arrays to `U[4, nx, ny]`, fluxes via `xp` slicing.
  2. Slip wall boundary condition (mirror the normal velocity).
  3. Output as image and `.vts`.
- **Validation:** isentropic vortex (exact solution, order ≈ 2); Sod along the diagonal (symmetry); 2D Riemann problem configuration 3 after Lax-Liu (qualitative vs. literature).

### M7 – 3D on Cartesian grids
- **Goal:** full 3D Euler equations; estimate the GPU memory budget.
- **Theory:** third flux direction; memory: 256³ cells × 5 variables × 8 bytes ≈ 0.67 GB per field, about 10 fields with RK stages and fluxes ≈ 7 GB (RX 9070 XT: 16 GB).
- **Steps:**
  1. `U[5, nx, ny, nz]`, code as dimension-generic as possible (loop over axes).
  2. Benchmark 64³, 128³, 256³ on CPU and GPU.
- **Validation:** spherical explosion after Toro (vs. 1D radial reference); 3D Sod in each axis direction gives identical profiles.

### M8 – Curvilinear structured grids
- **Goal:** FVM on general hexahedra: face vectors, volumes, physical boundary conditions.
- **Theory:** face normals and areas from node coordinates; cell volume (tetrahedral decomposition or divergence theorem); geometric conservation law and freestream preservation; slip wall; farfield via Riemann invariants / characteristic BCs.
- **Steps:**
  1. Generate a 2D grid with `gmsh` (transfinite), read it with `meshio` and sort to (i, j).
  2. Compute metrics, freestream test.
  3. Wall and farfield boundary conditions, extension to 3D.
- **Validation:** freestream on a distorted grid is preserved exactly (residual ≈ 0); supersonic ramp (oblique shock vs. θ-β-M relation); subsonic channel with bump (entropy error → 0 under refinement).

### M9 – 3D application and GPU optimisation
- **Goal:** a realistic 3D case runs fast enough to vary it interactively.
- **Theory:** kernel fusion; profiling with `rocprofv3`; convergence to steady state (residual history, local time stepping).
- **Steps:**
  1. Profile; write the most expensive steps (reconstruction + Riemann flux) as custom kernels.
  2. Compute a 3D channel with bump or an extruded ramp.
  3. Optional outlook: ONERA M6 wing with an external multiblock grid.
- **Validation:** mid-plane of the 3D channel matches the 2D solution from M8; residuals drop by at least 6 orders of magnitude.

### M10 – Outlook: meshes from STEP geometry
- **Goal:** mesh CAD geometry (STEP) with a library and compute on it, without a custom mesh generator.
- **Tools:** `gmsh` with the OpenCASCADE kernel reads STEP directly (`gmsh.model.occ.importShapes`); `meshio` passes the mesh to EulerCore.
- **Consequence for grid design:** a single (i, j, k) block only fits simple geometries. Two paths for CAD:
  1. **Multiblock structured:** decompose the geometry in gmsh into six-sided volumes, mesh each transfinitely. Each block stays an array `U[5, ni, nj, nk]`; blocks exchange ghost cells at interfaces. All kernels from M1–M9 stay usable; block decomposition is manual work in gmsh.
  2. **Unstructured FVM:** gmsh meshes STEP automatically (tets, prisms, hexes). The solver works with face lists (owner/neighbour as in OpenFOAM) and gather/scatter instead of slicing; GPU needs scatter-add (`cupyx.scatter_add` / `torch.index_add_`); MUSCL becomes gradient-based (Green-Gauss or least squares).
- **Design rules from now on:** `flux(UL, UR, n)` independent of indexing; metrics as arrays of face normals, areas and volumes; grid encapsulated in a `Grid` object.
- **Recommendation:** multiblock first with a simple STEP geometry (wedge or channel with bump), then optionally M11 unstructured.
- **Validation:** ramp or bump from STEP gives the same solution as the scripted gmsh grid from M8; a multiblock run is identical to a single-block run on the same grid.

## Environment

- Windows 11, VS Code with the WSL extension; Python and Claude Code run in WSL2 (Ubuntu 24.04).
- Python 3.12; numpy, scipy, matplotlib, pytest, pyvista, meshio, gmsh; from M5 cupy or torch.
- GPU: ROCm 7.2.1 in WSL2 (RX 9070 XT officially supported, PyTorch 2.9.1 official). Native Windows offers PyTorch only.
- ParaView on Windows opens `.vts` files via `\\wsl$\`.

## Validation cases

| Case | Milestone | Reference | Checks |
| --- | --- | --- | --- |
| Gaussian / square pulse | M1 | exact (shifted initial state) | order of convergence, diffusion/dispersion |
| Sod shock tube | M2, M4 | exact Riemann solver | shock, contact, rarefaction |
| Toro tests 1–5 | M3 | exact Riemann solver | robustness, entropy fix, near vacuum |
| Shu-Osher | M4 | high-resolution reference | fine structures behind a shock |
| Isentropic vortex | M6, M7 | exact (advected vortex) | order in 2D/3D |
| 2D Riemann, Lax-Liu config. 3 | M6 | literature figures | multi-dimensional wave interaction |
| Spherical explosion | M7 | 1D radial computation | 3D symmetry |
| Freestream preservation | M8 | exact (residual = 0) | metrics, GCL |
| Supersonic ramp | M8, M9 | θ-β-M relation | oblique shock, wall BC |
| Subsonic bump | M8, M9 | entropy = const. | numerical dissipation, farfield |

## References

- E. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed., Springer, 2009
- R. J. LeVeque, *Finite Volume Methods for Hyperbolic Problems*, Cambridge University Press, 2002
- J. Blazek, *Computational Fluid Dynamics: Principles and Applications*, 3rd ed., Elsevier, 2015
- C. Hirsch, *Numerical Computation of Internal and External Flows*, Vol. 1, 2nd ed., 2007
- P. D. Lax, X.-D. Liu, SIAM J. Sci. Comput. 19(2), 1998 (2D Riemann problems)
