import importlib.util
import zipfile
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "scripts" / "audit.py"
spec = importlib.util.spec_from_file_location("returnmap_audit", path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.mark.parametrize(
    "bad",
    [
        ".env",
        "work/data.sqlite",
        "src/returnmap/rasterize.cu",
        "src/returnmap/../extra.py",
        "weights.pth",
        "scripts/pose.txt",
        "demo.png",
    ],
)
def test_no_unreviewed_members(bad):
    with pytest.raises(ValueError):
        audit.source(bad, b"raw")


def test_replaced_font_and_renderer_rejected():
    for name in audit.PINNED:
        with pytest.raises(ValueError, match="provenance"):
            audit.source(name, b"unknown")


def test_no_added_binary_in_wheel(tmp_path):
    path = tmp_path / "return_map-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("returnmap/lib.so", b"extra")
    with pytest.raises(ValueError, match="unexpected"):
        audit.audit_archive(path, {})
