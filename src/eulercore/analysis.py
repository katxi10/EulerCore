"""Error norms and convergence orders."""

import numpy as np

from eulercore.backend import to_numpy, xp


def l1_error(phi, phi_ref, grid):
    """Discrete L1 norm  sum_i |phi_i - phi_ref_i| dx  over the interior cells."""
    diff = phi[..., grid.interior] - phi_ref[..., grid.interior]
    return float(to_numpy(xp.sum(xp.abs(diff)))) * grid.dx


def observed_order(ns, errors):
    """Observed order p between consecutive grids: log(e1/e2) / log(n2/n1)."""
    ns = np.asarray(ns, dtype=float)
    errors = np.asarray(errors, dtype=float)
    return np.log(errors[:-1] / errors[1:]) / np.log(ns[1:] / ns[:-1])


__all__ = ["l1_error", "observed_order"]
