"""Array backend switch.

All solver modules get their array library from here:

    from eulercore.backend import xp

Only NumPy is available for now (GPU backends are an optional later step). The backend is chosen once at import time
via the environment variable EULERCORE_BACKEND (default: "numpy").
"""

import os

BACKEND = os.environ.get("EULERCORE_BACKEND", "numpy").lower()

if BACKEND == "numpy":
    import numpy as xp
else:
    raise ValueError(
        f"Unknown backend {BACKEND!r}. Only 'numpy' is available for now."
    )


def to_numpy(a):
    """Return `a` as a NumPy array (for plotting, I/O and tests)."""
    import numpy as np

    return np.asarray(a)


__all__ = ["xp", "BACKEND", "to_numpy"]
