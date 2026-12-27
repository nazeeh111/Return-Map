"""Publish a reviewed Return Map commit and optional checked assets. Offline by default."""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import tempfile
from pathlib import Path

from audit import ROOT, SECRETS, VERSION, checkout, require
from release import ASSETS, check_release, digest

REPO = "nazeeh111/Return-Map"
REMOTE = f"https://github.com/{REPO}.git"
TAG = f"v{VERSION}"
TITLE = f"Return Map {VERSION}"
NAMES = set(ASSETS) | {"SHA256SUMS"}


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def check_authors(lines):
    fields = lines.splitlines()
    require(fields and len(fields) % 2 == 0, "missing author or committer")
    require(
        all(re.fullmatch(r"[A-Za-z0-9+._-]+@users\.noreply\.github\.com", s) for s in fields),
        "a commit does not use a GitHub no-reply identity",
    )


def preflight(sha):
    require(re.fullmatch(r"[0-9a-f]{40}", sha), "use the full reviewed commit SHA")
    require(command("git", "rev-parse", "HEAD") == sha, "different local revision")
    require(not command("git", "status", "--porcelain"), "use a clean checkout")
    require(command("git", "rev-parse", "--is-shallow-repository") == "false", "incomplete history")
    check_authors(command("git", "log", "--format=%ae%n%ce", sha))
    files = checkout()
    # Git pushes earlier versions too. Reject unexpected historical paths.
    names = set(command("git", "log", "--format=", "--name-only", sha).splitlines()) - {""}
    require(names <= set(files) | {"docs/trials.json"}, "review deleted historical files")
    # Scan each distinct version once, including intermediate snapshots of a file.
    objects = command("git", "rev-list", "--objects", sha).splitlines()
    listing = "\n".join(row.split(" ", 1)[0] for row in objects) + "\n"
    job = subprocess.run(
        ["git", "cat-file", "--batch"],
        input=listing.encode(),
        cwd=ROOT,
        stdout=subprocess.PIPE,
        check=True,
    )
    raw = io.BytesIO(job.stdout)
    for row in objects:
        oid, kind, size = raw.readline().split()
        value = raw.read(int(size))
        require(row.split(" ", 1)[0] == oid.decode() and raw.read(1) == b"\n", "invalid Git object")
        if kind == b"tree":
            continue
        if kind == b"blob" and b"\x00" in value:
            require(files.get(row.partition(" ")[2]) == value, "unreviewed historical binary")
        else:
            require(not SECRETS.search(value), "private text in Git history")


def check_destination():
    """Validate both fetch and push routes, including Git URL rewrites and pushurl."""
    require(command("git", "symbolic-ref", "HEAD") == "refs/heads/main", "main must be checked out")
    require(
        command("git", "for-each-ref", "--format=%(upstream)", "refs/heads/main")
        == "refs/remotes/origin/main",
        "main must track origin/main",
    )
    for mode in ((), ("--push",)):
        require(
            command("git", "remote", "get-url", *mode, "--all", "origin") == REMOTE,
            "unexpected origin URL or additional destination",
        )
    require(
        command("git", "config", "--bool", "--default=false", "--get", "remote.origin.mirror")
        == "false",
        "refusing to mirror refs",
    )


def refs():
    check_destination()
    rows = command(
        "git", "ls-remote", "origin", "refs/heads/main", f"refs/tags/{TAG}", f"refs/tags/{TAG}^{{}}"
    )
    result = {name: sha for sha, name in (row.split() for row in rows.splitlines())}
    require("refs/heads/main" in result, "remote main missing")
    tag = result.get(f"refs/tags/{TAG}^{{}}", result.get(f"refs/tags/{TAG}"))
    return result["refs/heads/main"], tag


def push(sha):
    head, _ = refs()
    if head != sha:
        command("git", "merge-base", "--is-ancestor", head, sha)
        command("git", "diff", "--check", head, sha)
        check_destination()
        require(command("git", "rev-parse", "HEAD") == sha, "local main changed")
        command(
            "git",
            "-c",
            "push.followTags=false",
            "push",
            "--recurse-submodules=no",
            "origin",
            f"{sha}:refs/heads/main",
        )
    require(refs()[0] == sha, "remote main differs")
    print(f"https://github.com/{REPO}/commit/{sha}", flush=True)


def gh(*args):
    return command("gh", "release", *args, "--repo", "github.com/" + REPO)


def lookup():
    pages = json.loads(
        command(
            "gh",
            "api",
            "--hostname",
            "github.com",
            "--paginate",
            "--slurp",
            f"repos/{REPO}/releases?per_page=100",
        )
    )
    matches = [r for page in pages for r in page if r["tag_name"] == TAG]
    require(len(matches) <= 1, "multiple matching releases")
    return matches[0] if matches else None


def inventory(folder):
    return {
        name: (path.stat().st_size, "sha256:" + digest(path))
        for name in sorted(NAMES)
        if (path := folder / name).is_file() and not path.is_symlink()
    }


def missing_assets(release, sha, expected, notes):
    require(
        release is not None
        and release["target_commitish"] == sha
        and release["tag_name"] == TAG
        and release["name"] == TITLE
        and not release["prerelease"]
        and (release["body"] or "").replace("\r\n", "\n").strip() == notes,
        "release does not match the reviewed draft",
    )
    seen = set()
    for asset in release["assets"]:
        name = asset["name"]
        require(
            name not in seen
            and asset["state"] == "uploaded"
            and expected.get(name) == (asset["size"], asset.get("digest")),
            "unexpected, unfinished or changed release asset",
        )
        seen.add(name)
    return sorted(set(expected) - seen)


def publish(sha, folder, expected):
    notes = (
        "Open station.html or station-stereo.html for a generated eviction, lookalike and return. "
        "Open results.html for the measured recorded-input comparisons. "
        "The CPU implementation can lose tracking, exceed reservations and miss deadlines. "
        "No 10 Hz journey completed on the evaluation host. CUDA systems were not measured.\n\n"
        f"[Results and limits](https://github.com/{REPO}/blob/{sha}/docs/RESULTS.md) · "
        f"[Verification](https://github.com/{REPO}/blob/{sha}/docs/RELEASE.md)"
    )
    head, tag = refs()
    require(head == sha and tag in (None, sha), "branch or tag differs")
    item = lookup()
    if item is None:
        gh("create", TAG, "--draft", "--target", sha, "--title", TITLE, "--notes", notes)
        item = lookup()
    missing = missing_assets(item, sha, expected, notes)
    if missing:
        require(item["draft"], "published assets missing")
        require(inventory(folder) == expected, "local assets changed")
        gh("upload", TAG, *(str(folder / name) for name in missing))
        item = lookup()
        require(not missing_assets(item, sha, expected, notes), "incomplete upload")
    if item["draft"]:
        head, tag = refs()
        require(head == sha and tag in (None, sha), "branch or tag moved during upload")
        gh("edit", TAG, "--draft=false")
    final = lookup()
    require(
        not missing_assets(final, sha, expected, notes)
        and not final["draft"]
        and refs() == (sha, sha),
        "release or tag verification failed",
    )
    # The downloaded checksum list alone cannot authenticate its own contents.
    with tempfile.TemporaryDirectory(dir=folder.parent, ignore_cleanup_errors=True) as tmp:
        gh("download", TAG, "--dir", tmp)
        require(inventory(Path(tmp)) == expected, "download differs from checked build")
        check_release(Path(tmp))
    print(final["html_url"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("commit", help="full audited SHA")
    p.add_argument("--assets", type=Path, help="directory assembled by scripts/release.py")
    p.add_argument(
        "--push", action="store_true", help="fast-forward the official GitHub main branch"
    )
    p.add_argument(
        "--publish", action="store_true", help="upload, publish and re-download the release"
    )
    args = p.parse_args()
    if args.publish and args.assets is None:
        p.error("--publish requires --assets")
    preflight(args.commit)
    if args.assets:
        assets = args.assets.resolve(strict=True)
        check_release(assets)
        expected = inventory(assets)
        require(set(expected) == NAMES, "asset names differ")
    if args.push:
        push(args.commit)
    if args.publish:
        publish(args.commit, assets, expected)
    if not (args.push or args.publish):
        print(f"Offline checks passed for {args.commit}. No network request made.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"{error.cmd[0]} failed with exit code {error.returncode}. Verify the remote state before retrying."
        ) from None
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
