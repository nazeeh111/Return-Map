"""Equivalence to the original full-canvas Gaussian filters, including seams."""

import cv2
import numpy as np
import pytest

from returnmap.appearance import _filter_bands


@pytest.mark.parametrize("height,width", [(1, 3), (48, 61), (49, 99), (127, 235), (360, 480)])
def test_footprints_across_boundaries(height, width):
    rng = np.random.default_rng(17)
    values = rng.uniform(0, 255, size=(height, width, 6)).astype(np.float32)
    sigma = rng.choice([0, 1, 1.6, 2, 3.2, 4, 11], size=(height, width)).astype(np.float32)
    # Keep support in the two rows on either side of a strip boundary.
    if height > 48:
        sigma[:46] = 0
        sigma[46:49, ::3] = 4.5
    full = np.zeros_like(values)
    for lo, hi, s in ((0, 1.6, 1.2), (1.6, 3.2, 2.35), (3.2, np.inf, 4.2)):
        mask = (sigma > lo) & (sigma <= hi)
        layer = np.zeros_like(values)
        layer[mask] = values[mask]
        k = 2 * int(np.ceil(2 * s)) + 1
        full += cv2.GaussianBlur(layer, (k, k), s, borderType=cv2.BORDER_CONSTANT) * (s * s)
    for rows in (31, 48):
        bands = _filter_bands(values, sigma, width, height, rows)
        np.testing.assert_array_equal(bands, full)
