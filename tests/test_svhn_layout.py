"""Check _svhn_nchw normalises both layouts to (N,3,32,32) with identical content."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import core_k

rng = np.random.default_rng(0)
hwc = rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
chw = np.transpose(hwc, (0, 3, 1, 2)).copy()
a = core_k._svhn_nchw(hwc)
b = core_k._svhn_nchw(chw)
assert a.shape == (4, 3, 32, 32) and b.shape == (4, 3, 32, 32)
assert np.array_equal(a, chw) and np.array_equal(a, b)
# channel identity: pixel (i, y, x, c) must land at (i, c, y, x)
assert a[0, 2, 5, 7] == hwc[0, 5, 7, 2]
try:
    core_k._svhn_nchw(np.zeros((4, 32, 32, 4), dtype=np.uint8))
    raise SystemExit("should have failed")
except AssertionError:
    pass
print("SVHN_LAYOUT_OK", core_k._svhn_nchw(np.zeros((2, 3, 32, 32))).shape)
