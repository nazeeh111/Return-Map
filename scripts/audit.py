"""Check staged sources and release archives against the distribution inventory."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import re
import stat
import subprocess
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.1.0"
STEM = f"return_map-{VERSION}"
WHEEL = f"{STEM}-py3-none-any.whl"
SOURCE = f"{STEM}.tar.gz"
PREFIX = f"{STEM}.dist-info/"
PINNED = {
    "docs/station.png": "e440c4efd1e79db0c6977c2b519d1c74c30d8cc395c1e462f4748455aa06d812",
    "src/returnmap/viewer/PublicSans-Regular.woff2": "f3931c3c3ec5301043634ac8f39bcfa7b30d29181864f2fd0c3e6796feacc471",
    "src/returnmap/viewer/PublicSans-SemiBold.woff2": "f99ffc265cc790e0f058a9f430a465c88996008327abb0f8561cb713add40d73",
    "src/returnmap/viewer/OFL.txt": "157a9e77f7580246e97c769490e2e977ae94399f9d30f4556015c41fe8c28bac",
    "src/returnmap/appearance.py": "dd9801076ba9f07875967ffe0dc3644d7c7aa51acb47abc5dfacf5276e8efcf5",
    "src/returnmap/viewer/raster.js": "90bc063a68575a0dbe91555e94b306db4668dca49a94d1d1fae31d9eea426c9b",
}
TOP = {".gitattributes", ".gitignore", "LICENSE", "NOTICE.md", "README.md", "pyproject.toml"}
EXTENSIONS = {
    "src": {".py", ".js", ".css", ".html"},
    "docs": {".md", ".json"},
    "tests": {".py", ".cjs"},
    "examples": {".py", ".cjs"},
    "scripts": {".py", ".cc"},
}
SECRETS = re.compile(
    rb"(?i)(?:-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16}|/(?:Users|home)/[^/\s]+/|https?://[^/\s]+:[^/\s]+@)"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_name(name):
    path = PurePosixPath(name)
    require(
        not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name
        and path.as_posix() == name
        and path.parts,
        f"unsafe path {name}",
    )
    return path


def source(name, raw):
    path = validate_name(name)
    allowed = path.suffix in EXTENSIONS.get(path.parts[0], set())
    require(
        name in TOP
        or name in PINNED
        or name in ("scripts/orb2/CMakeLists.txt", "examples/results.html")
        or allowed,
        f"unreviewed member {name}",
    )
    if name in PINNED:
        require(
            hashlib.sha256(raw).hexdigest() == PINNED[name],
            f"recheck provenance and license for {name}",
        )
    if path.suffix in (".woff2", ".png") and name in PINNED:
        return
    raw.decode("utf-8")
    require(not SECRETS.search(raw), f"possible private data in {name}")
    require(b"\x00" not in raw, f"unexpected binary {name}")
    if name.startswith("src/"):
        require(
            not re.search(
                rb"(?i)(cuda_rasterizer|diff.gaussian.raster|graphdeco|\bimport torch\b)", raw
            ),
            f"unexpected renderer dependency in {name}",
        )


def checkout():
    # Read only tracked, staged names. Do not crawl recordings or local environments.
    index = subprocess.check_output(["git", "ls-files", "-z", "--stage"], cwd=ROOT)
    subprocess.run(["git", "diff", "--quiet"], cwd=ROOT, check=True)
    files = {}
    for item in index.rstrip(b"\0").split(b"\0"):
        metadata, filename = item.split(b"\t", 1)
        mode, _, stage = metadata.split()
        name = filename.decode()
        validate_name(name)
        require(mode in (b"100644", b"100755") and stage == b"0", f"not a regular file {name}")
        path = ROOT / name
        require(not path.is_symlink(), f"symlink {name}")
        raw = path.read_bytes()
        source(name, raw)
        files[name] = raw
    require(TOP | set(PINNED) <= set(files), "missing required source, renderer, font or license")
    require(
        b"MIT License" in files["LICENSE"]
        and b"SIL OPEN FONT LICENSE" in files["src/returnmap/viewer/OFL.txt"],
        "missing license text",
    )
    require(
        files["LICENSE"] in files["src/returnmap/viewer/index.html"],
        "offline viewer must carry its own distribution notice",
    )
    for part in (
        b"appearance.py",
        b"raster.js",
        b"Public Sans",
        b"ORB-SLAM2",
        b"DiskChunGS",
        b"Niantic SPZ",
    ):
        require(part in files["NOTICE.md"], f"missing notice for {part!r}")
    return files


def members(path):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            directories = set()
            for info in z.infolist():
                if info.is_dir():
                    name = info.filename
                    require(
                        name not in directories
                        and name
                        in {"returnmap/", "returnmap/viewer/", PREFIX, PREFIX + "licenses/"}
                        and stat.S_ISDIR(info.external_attr >> 16)
                        and info.file_size == 0,
                        f"unexpected wheel directory {name}",
                    )
                    directories.add(name)
                    continue
                require(
                    not stat.S_ISLNK(info.external_attr >> 16) and info.file_size < 5_000_000,
                    f"unsafe wheel member {info.filename}",
                )
                yield info.filename, z.read(info)
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as tar:
            directories = set()
            files = set()
            for info in tar:
                name = validate_name(info.name)
                if info.isdir():
                    require(
                        name not in directories and name.parts[0] == STEM and info.size == 0,
                        f"unsafe directory {name}",
                    )
                    directories.add(name)
                    continue
                files.update(name.parents)
                require(
                    info.isfile() and info.size < 5_000_000 and name.parts[0] == path.name[:-7],
                    f"unsafe sdist member {info.name}",
                )
                yield "/".join(name.parts[1:]), tar.extractfile(info).read()
            require(directories <= files, "unexpected empty sdist directory")
    else:
        raise ValueError(f"not a source or wheel archive: {path}")


def check_metadata(raw, readme):
    require(not SECRETS.search(raw), "private package metadata")
    headers, separator, description = raw.partition(b"\n\n")
    require(separator and description == readme, "description differs from README")
    meta = BytesParser().parsebytes(headers + separator, headersonly=True)
    require(not meta.defects and meta.get_payload() == "", "invalid package metadata")
    required = {
        "Name": ["return-map"],
        "Version": [VERSION],
        "Summary": ["Stream RGB-D and rectified stereo into a paged 3D map"],
        "Author": ["Return Map contributors"],
        "Project-URL": ["Repository, https://github.com/nazeeh111/Return-Map"],
        "License-Expression": ["MIT"],
        "License-File": ["LICENSE", "NOTICE.md"],
        "Requires-Python": [">=3.10"],
        "Description-Content-Type": ["text/markdown"],
        "Provides-Extra": ["test"],
        "Requires-Dist": [
            "numpy>=1.26,<3",
            "opencv-python-headless>=4.10,<5",
            "pytest>=8,<10 ; extra == 'test'",
        ],
    }
    require(meta.get_all("Metadata-Version") in (["2.4"], ["2.5"]), "unsupported metadata version")
    require(set(meta.keys()) == set(required) | {"Metadata-Version"}, "unrecognized metadata")
    for name, wanted in required.items():
        values = [item.replace('"', "'") for item in meta.get_all(name)]
        require(sorted(values) == sorted(wanted), f"wrong {name} in package metadata")


def check_wheel(metadata, entries):
    required = {"METADATA", "WHEEL", "entry_points.txt", "RECORD"}
    require(
        set(metadata) == required, f"missing wheel metadata: {sorted(required - metadata.keys())}"
    )
    wheel = BytesParser().parsebytes(metadata["WHEEL"], headersonly=True)
    require(
        not wheel.defects
        and not wheel.get_payload()
        and set(wheel.keys()) == {"Wheel-Version", "Root-Is-Purelib", "Generator", "Tag"}
        and wheel.get_all("Wheel-Version") == ["1.0"]
        and wheel.get_all("Root-Is-Purelib") == ["true"]
        and wheel.get_all("Tag") == ["py3-none-any"]
        and len(wheel.get_all("Generator")) == 1
        and re.fullmatch(r"uv 0\.11\.\d+", wheel["Generator"]),
        "unexpected wheel type",
    )
    require(
        metadata["entry_points.txt"].decode().rstrip("\n").splitlines()
        == ["[console_scripts]", "return-map = returnmap.cli:main"],
        "unrecognized entry point",
    )
    entries[PREFIX + "RECORD"] = ("", "")
    for row in csv.reader(io.StringIO(metadata["RECORD"].decode("utf-8")), strict=True):
        require(
            len(row) == 3 and entries.pop(row[0], None) == tuple(row[1:]),
            "invalid RECORD path, size or digest",
        )
    require(not entries, "incomplete RECORD")


def audit_archive(path, expected):
    wheel = path.suffix == ".whl"
    require(path.name == (WHEEL if wheel else SOURCE), "unexpected distribution name")
    seen, included = set(), set()
    entries, metadata = {}, {}
    for name, raw in members(path):
        validate_name(name)
        require(name not in seen, "duplicate archive member")
        seen.add(name)
        if wheel:
            if name != PREFIX + "RECORD":
                digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=")
                entries[name] = ("sha256=" + digest.decode("ascii"), str(len(raw)))
            if name.startswith("returnmap/"):
                key = "src/" + name
            else:
                require(name.startswith(PREFIX), f"unrecognized wheel path {name}")
                key = name[len(PREFIX) :]
                if key in {"METADATA", "WHEEL", "entry_points.txt", "RECORD"}:
                    require(not SECRETS.search(raw), f"private data in {name}")
                    metadata[key] = raw
                    continue
                require(
                    key in {"licenses/LICENSE", "licenses/NOTICE.md"},
                    f"unrecognized metadata {key}",
                )
                key = key.split("/")[1]
        elif name == "PKG-INFO":
            metadata["METADATA"] = raw
            continue
        else:
            key = name
        require(key in expected and expected[key] == raw, f"unexpected or changed file {name}")
        included.add(key)
    need = (
        {k for k in expected if k.startswith("src/") or k in {"LICENSE", "NOTICE.md"}}
        if wheel
        else set(expected)
    )
    require(need == included, f"incomplete archive: {sorted(need - included)}")
    require("METADATA" in metadata, "missing package metadata")
    check_metadata(metadata["METADATA"], expected["README.md"])
    if wheel:
        check_wheel(metadata, entries)
    return {"members": len(seen), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    files = checkout()
    report = {
        "reviewed": len(files),
        "renderer_font_and_figure_pins": len(PINNED),
        "archives": {Path(name).name: audit_archive(Path(name), files) for name in sys.argv[1:]},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
