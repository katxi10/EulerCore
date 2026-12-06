import numpy as np

import eulercore
from eulercore.backend import BACKEND, to_numpy, xp


def test_package_imports():
    assert eulercore.__version__


def test_default_backend_is_numpy():
    assert BACKEND == "numpy"
    assert xp is np


def test_to_numpy_roundtrip():
    a = xp.linspace(0.0, 1.0, 11)
    b = to_numpy(a)
    assert isinstance(b, np.ndarray)
    assert b.dtype == np.float64
    np.testing.assert_array_equal(b, np.linspace(0.0, 1.0, 11))
