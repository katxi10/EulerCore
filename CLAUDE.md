# CLAUDE.md – EulerCore

Instructions for Claude Code in this repository. Read `docs/PLAN.md` before starting any task.

## About the project

EulerCore is a personal learning project: a finite-volume solver for the incompressible Euler equations in Python, built up from 1D to 2D to 3D. GPU acceleration on the owner's AMD GPU (RX 9070 XT, RDNA4, gfx1201) is an optional later step; compressible flow is only an outlook. The owner holds a B.Sc. in aerospace engineering and has CFD experience (OpenFOAM, STAR-CCM+). The aim is to deepen CFD understanding, not just to get a working solver.

## Communication

- Explain in **German**; write code, comments, docstrings, commit messages and file names in **English**.
- Work in small steps. Before writing code, explain the theory behind the step (equations, why the method works, what can go wrong).
- Claude writes the code, including the core algorithms (convective fluxes, Poisson solver, projection step, time integration), tests and helper code. The owner steers, reviews and asks questions. Because the aim is understanding, explain the theory before each step and, after writing a core algorithm, walk through the key lines of the code and connect them to the equations.
- Technical terms and prior CFD knowledge can be assumed; no need to explain basics like CFL or conservation form from scratch, but connect them to the code.

## Current step

**2D-2 – Pressure Poisson solver in 2D** on branch `dim-2d` (see `docs/PLAN.md`). Update this line when a step is finished.

## Environment

- Windows 11, VS Code with the WSL extension, code runs in WSL2 (Ubuntu 24.04).
- Repository lives in the WSL file system (`~/`), not under `/mnt/c`.
- Python 3.12. CPU stack: numpy, scipy, matplotlib, pytest. Mesh/output: gmsh, meshio, pyvista (ParaView for viewing).
- GPU (optional, step 3D-3): ROCm 7.2.1 in WSL2; try CuPy first, PyTorch-ROCm as fallback.

## Design rules

- **Keep it simple.** Uniform Cartesian grids, incompressible inviscid flow, constant density. Add generality only when a step in `docs/PLAN.md` asks for it.
- **Correct first, then fast.** NumPy on the CPU is the reference. Validation in float64.
- **Backend switch in one place:** `src/eulercore/backend.py` provides `xp`. Solver modules use `xp`, not `numpy` directly, so a GPU backend can be added later.
- **Vectorised operations only,** no Python loops over cells (except in deliberately simple teaching versions, e.g. a hand-written Jacobi solver).
- **Staggered (MAC) grid from 2D on:** velocity components on faces, pressure in cells; each component is its own array (`u`, `v`, `w`, `p`).
- **Grid objects:** `Grid1D`, `Grid2D`, `Grid3D` hold geometry and sizes; solver functions take the grid as an argument.
- **Operators as functions:** `divergence`, `gradient`, `laplacian`, `convection` are separate, tested functions, reused by the time loop.
- **Pressure solve behind one interface:** `solve_poisson(rhs, grid, bc)` so direct, CG and FFT solvers are interchangeable.

## Code style (owner's preference, same as in their "Pore Network Model" project)

- **Comments with `#`, not docstrings,** for functions and classes: a `#` block directly above `def`/`class` says what it does, its parameters (`# Parameters:`) and return values (`# Returns:`). The module docstring at the top of a file stays as the file header.
- **Files are split into numbered chapters** with banners:

  ```python
  # =============================================================================
  # 1) Boundary conditions
  # =============================================================================
  ```

  Two blank lines before a banner, none after it.
- **Validation cases** (`cases/`): chapters `Settings`, `Helper functions`, `Plots and studies`, `Run`. No `main()` function: the run steps sit directly under `if __name__ == "__main__":` as numbered (indented) chapters.
- **Tests:** chapter `Setup and helpers` first, then one chapter per topic.
- Short `#` comments above each logical block of code, as in the rest of the repository.

## Branches

- One branch per dimension: `dim-1d`, `dim-2d`, `dim-3d`. Work for a dimension goes on its branch.
- A dimension is merged into `main` via pull request once all its validation tests pass. The next dimension branch is created from `main` after that merge.

## Testing and validation

- Every step ends with a validation case in `cases/` and a pytest in `tests/` that checks the L1 error against the reference below a threshold.
- Run `pytest` before every commit.

## Keeping docs up to date

- `docs/PLAN.md` is the single source of truth for the work plan. When a step is done or the plan changes, update it (status column and notes) in the same PR.
- Theory notes per step go to `docs/notes/` (German is fine there).
