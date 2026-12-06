# CLAUDE.md – EulerCore

Instructions for Claude Code in this repository. Read `docs/PLAN.md` before starting any task.

## About the project

EulerCore is a personal learning project: a 3D finite-volume solver for the compressible Euler equations in Python, accelerated on an AMD GPU (RX 9070 XT, RDNA4, gfx1201). The owner holds a B.Sc. in aerospace engineering and has CFD experience (OpenFOAM, STAR-CCM+). The aim is to deepen CFD understanding, not just to get a working solver.

## Communication

- Explain in **German**; write code, comments, docstrings, commit messages and file names in **English**.
- Work in small steps. Before writing code, explain the theory behind the step (equations, why the method works, what can go wrong).
- The owner writes the core algorithms (fluxes, Riemann solvers, reconstruction, time integration) themselves, with the close help of Claude. Claude explains, reviews, points out bugs, writes tests and helper code (plotting, I/O, setup). Only write a core algorithm in full when explicitly asked.
- Technical terms and prior CFD knowledge can be assumed; no need to explain basics like CFL or conservation form from scratch, but connect them to the code.

## Current milestone

**M0 – Setup and equations** (see `docs/PLAN.md`). Update this line when a milestone is finished.

## Environment

- Windows 11, VS Code with the WSL extension, code runs in WSL2 (Ubuntu 24.04).
- Repository lives in the WSL file system (`~/`), not under `/mnt/c`.
- Python 3.12. CPU stack: numpy, scipy, matplotlib, pytest. Mesh/output: gmsh, meshio, pyvista (ParaView for viewing).
- GPU from M5: ROCm 7.2.1 in WSL2; try CuPy first, PyTorch-ROCm as fallback.

## Design rules

- **Correct first, then fast.** NumPy on the CPU is the reference. GPU results must match it (float64 deviation < 1e-12). Validation in float64; GPU performance measured in float32 as well.
- **Backend switch in one place:** `src/eulercore/backend.py` provides `xp` (numpy or cupy/torch). No module imports numpy directly for solver arrays.
- **Data layout:** conservative variables as one array `U[nvar, nx, ny, nz]` (structure of arrays), ghost cells included. Vectorised operations only, no Python loops over cells.
- **Riemann solvers are grid-independent:** `flux(UL, UR, n) -> F` on face states with a unit normal, so they work on Cartesian, curvilinear, multiblock and later unstructured grids.
- **Metrics as arrays:** face normals, face areas and cell volumes (from M8 on). Cartesian grids use the same interface.
- **Grid object:** the grid is encapsulated in a `Grid` class so that a list of blocks can replace it later (STEP import, multiblock, M10).
- **Meshes come from libraries** (gmsh, meshio). Do not write a mesh generator.

## Testing and validation

- Every milestone ends with a validation case in `cases/` and a pytest in `tests/` that checks the L1 error against the reference below a threshold.
- Run `pytest` before every commit.
- One branch and one pull request per milestone.

## Keeping docs up to date

- `docs/PLAN.md` is the single source of truth for the work plan. When a milestone is done or the plan changes, update it (status column and notes) in the same PR.
- Theory notes per milestone go to `docs/notes/` (German is fine there).
