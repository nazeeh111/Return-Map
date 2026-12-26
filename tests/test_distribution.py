import base64
import hashlib
import importlib.util
import json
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


# A tiny valid wheel. Corrupt the packaging independently of the source payloads.
METADATA = b"""Metadata-Version: 2.5
Name: return-map
Version: 0.1.0
Summary: Stream RGB-D and rectified stereo into a paged 3D map
Project-URL: Repository, https://github.com/nazeeh111/Return-Map
Author: Return Map contributors
License-Expression: MIT
License-File: LICENSE
License-File: NOTICE.md
Requires-Python: >=3.10
Requires-Dist: numpy>=1.26,<3
Requires-Dist: opencv-python-headless>=4.10,<5
Provides-Extra: test
Requires-Dist: pytest>=8,<10 ; extra == 'test'
Description-Content-Type: text/markdown

Readme
"""


def wheel_fixture():
    files = {
        "returnmap/__init__.py": b"",
        audit.PREFIX + "METADATA": METADATA,
        audit.PREFIX + "WHEEL": (
            b"Wheel-Version: 1.0\nGenerator: uv 0.11.20\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
        audit.PREFIX + "entry_points.txt": b"[console_scripts]\nreturn-map = returnmap.cli:main\n",
    }
    record = b""
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        record += name.encode() + b",sha256=" + digest + b"," + str(len(data)).encode() + b"\n"
    files[audit.PREFIX + "RECORD"] = record + (audit.PREFIX + "RECORD,,\n").encode()
    return files


def verify_wheel(tmp_path, members):
    path = tmp_path / audit.WHEEL
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return audit.audit_archive(path, {"README.md": b"Readme\n", "src/returnmap/__init__.py": b""})


@pytest.mark.parametrize("omit", ["entry_points.txt", "WHEEL", "RECORD", "METADATA"])
def test_all_installation_files_required(tmp_path, omit):
    files = wheel_fixture()
    assert verify_wheel(tmp_path, files)["members"] == 5
    del files[audit.PREFIX + omit]
    with pytest.raises(ValueError, match="missing"):
        verify_wheel(tmp_path, files)


@pytest.mark.parametrize(
    "file,before,after,message",
    [
        ("METADATA", b"0.1.0", b"0.2.0", "Version"),
        ("METADATA", b"numpy", b"other", "Requires-Dist"),
        ("METADATA", b"MIT", b"unknown", "License"),
        ("entry_points.txt", b"cli:main", b"other:main", "entry point"),
        ("WHEEL", b"py3-none-any", b"py3-none-other", "wheel type"),
        ("RECORD", b",sha256=", b",sha256=x", "RECORD"),
        ("RECORD", b",0\n", b",1\n", "RECORD"),
        ("RECORD", b",,\n", b",,0\n", "RECORD"),
    ],
)
def test_wheel_metadata_integrity(tmp_path, file, before, after, message):
    files = wheel_fixture()
    files[audit.PREFIX + file] = files[audit.PREFIX + file].replace(before, after)
    with pytest.raises(ValueError, match=message):
        verify_wheel(tmp_path, files)


def test_packaged_station_rejects_swapped_images_and_timestamp(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(path.parent))
    from check_restart import verify
    from release import check_recording

    from returnmap import Mapper
    from returnmap.demo import DEMO_CONFIG, record
    from returnmap.recording import samples

    directory = tmp_path / "rgbd"
    manifest = record(directory, challenge=True)
    original = tmp_path / "stopped.rmap"
    with Mapper(original, DEMO_CONFIG) as engine:
        engine.process(next(iter(samples(manifest))).decode())
    before = original.read_bytes()
    result = verify(original, manifest, tmp_path / "reopened")
    assert result["retry_byte_identical"] and result["next_retry_duplicate"]
    assert result["durable_frames"] == 1 and result["reopened_frames"] == 2
    assert original.read_bytes() == before

    class Archive:
        def read(self, name):
            return (tmp_path / name).read_bytes()

    archive = Archive()
    assert len(check_recording(archive, "rgbd")) == 49
    a, b = (directory / f"rgb-{i:04}.png" for i in (0, 1))
    left, right = a.read_bytes(), b.read_bytes()
    assert left != right
    a.write_bytes(right)
    b.write_bytes(left)
    with pytest.raises(ValueError, match="observations"):
        check_recording(archive, "rgbd")
    a.write_bytes(left)
    b.write_bytes(right)
    rows = manifest.read_text().splitlines()
    rows[-1] = json.dumps(dict(json.loads(rows[-1]), time=5.0))
    manifest.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="timestamp"):
        check_recording(archive, "rgbd")


def test_extra_directory_rejected(tmp_path):
    members = wheel_fixture()
    members["foreign/"] = b""
    with pytest.raises(ValueError, match="directory"):
        verify_wheel(tmp_path, members)
