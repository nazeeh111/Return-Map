"""Intensity JPEGs are dimension-checked before OpenCV allocation. Depth stays lossless."""

import cv2
import numpy as np
import pytest

from returnmap import Camera
from returnmap.recording import Sample, jpeg_size


@pytest.mark.parametrize("progressive", [0, 1])
def test_jpeg_pair_and_geometry_validation(tmp_path, monkeypatch, progressive):
    image = tmp_path / "intensity.jpg"
    depth = tmp_path / "depth.png"
    camera = Camera(96, 64, 80, 80, 47.5, 31.5)
    bgr = np.full((64, 96, 3), [30, 85, 190], np.uint8)
    assert cv2.imwrite(str(image), bgr, [cv2.IMWRITE_JPEG_PROGRESSIVE, progressive])
    assert cv2.imwrite(str(depth), np.full((64, 96), 1480, "<u2"))
    assert jpeg_size(image) == (96, 64)
    sample = Sample(0.0, camera, image, depth, 1000.0)
    frame = sample.decode()
    np.testing.assert_allclose(frame.depth, 1.48)
    np.testing.assert_allclose(frame.rgb, bgr[:, :, ::-1], atol=3)
    altered = Camera(99, 64, 80, 80, 47.5, 31.5)
    monkeypatch.setattr(cv2, "imread", lambda *_: pytest.fail("decoder reached"))
    with pytest.raises(ValueError, match="mismatched"):
        Sample(0.0, altered, image, depth, 1000.0).decode()
    with pytest.raises(ValueError, match="pixel limit"):
        sample.decode(pixel_limit=99)
    (tmp_path / "range.jpg").write_bytes(image.read_bytes())
    with pytest.raises(ValueError, match="PNG"):
        Sample(0, camera, image, tmp_path / "range.jpg", 1000.0).decode()


def test_reject_truncated_jpeg_headers(tmp_path):
    path = tmp_path / "corrupt.jpg"
    for blob in (
        b"no",
        b"\\xff\\xd8\\xff",
        b"\\xff\\xd8\\xff\\xe0\\x00\\x01",
        b"\\xff\\xd8\\xff\\xc0\\x00\\x11\\x08",
    ):
        path.write_bytes(blob)
        with pytest.raises(ValueError, match="JPEG"):
            jpeg_size(path)


def test_bedroom_starts_at_zero_and_detects_gaps(tmp_path):
    from returnmap.recording import samples

    (tmp_path / "image").mkdir()
    (tmp_path / "depth").mkdir()
    for index in (0, 1, 3):
        (tmp_path / "image" / f"{index:06}.jpg").touch()
        (tmp_path / "depth" / f"{index:06}.png").touch()
    stream = samples(tmp_path)
    assert next(stream).time == 0.0
    assert next(stream).time == 1 / 30
    with pytest.raises(ValueError, match="gap"):
        next(stream)
    (tmp_path / "image" / "000002.jpg").touch()
    with pytest.raises(ValueError, match="incomplete"):
        list(samples(tmp_path))
