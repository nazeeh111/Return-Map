"""The manual publisher must stop before exposing unreviewed contents."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def publisher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import publish

    return publish


def test_no_personal_author_or_committer(publisher):
    alias = "123+writer@users.noreply.github.com"
    publisher.check_authors(f"{alias}\n{alias}")
    for bad in (
        "",
        alias,
        f"owner@example.invalid\n{alias}",
        f"{alias}\nwriter@users.noreply.github.com.invalid",
    ):
        with pytest.raises(ValueError):
            publisher.check_authors(bad)


def test_local_preflight_checks_intermediate_blobs(publisher, tmp_path, monkeypatch):
    folder = tmp_path / "src"

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q", "-b", "main", str(folder))
    for name, value in (
        ("user.name", "Writer"),
        ("user.email", "123+writer@users.noreply.github.com"),
        ("commit.gpgSign", "false"),
    ):
        git("-C", str(folder), "config", name, value)
    tracked = folder / "README.md"
    tracked.write_text("before")
    git("-C", str(folder), "add", "README.md")
    git("-C", str(folder), "commit", "-qm", "base")
    tracked.write_text("after")
    git("-C", str(folder), "commit", "-qam", "second")
    sha = git("-C", str(folder), "rev-parse", "HEAD")
    monkeypatch.setattr(publisher, "ROOT", folder)
    monkeypatch.setattr(publisher, "checkout", lambda: {"README.md": tracked.read_bytes()})
    publisher.preflight(sha)
    tracked.write_bytes(b"opaque\x00data")
    git("-C", str(folder), "commit", "-qam", "intermediate")
    tracked.write_text("after")
    git("-C", str(folder), "commit", "-qam", "later")
    with pytest.raises(ValueError, match="historical binary"):
        publisher.preflight(git("-C", str(folder), "rev-parse", "HEAD"))


def test_only_configured_main_and_verified_fast_forward(publisher, monkeypatch):
    old, new = "a" * 40, "b" * 40
    allowed = {
        ("symbolic-ref", "HEAD"): "refs/heads/main",
        ("for-each-ref", "--format=%(upstream)", "refs/heads/main"): "refs/remotes/origin/main",
        ("remote", "get-url", "--all", "origin"): publisher.REMOTE,
        ("remote", "get-url", "--push", "--all", "origin"): publisher.REMOTE,
        ("config", "--bool", "--default=false", "--get", "remote.origin.mirror"): "false",
        ("rev-parse", "HEAD"): new,
        ("merge-base", "--is-ancestor", old, new): "",
        ("diff", "--check", old, new): "",
    }
    writes = []
    remote = old
    stale = False

    def git(program, *args):
        nonlocal remote
        assert program == "git"
        if args[:2] == ("ls-remote", "origin"):
            return f"{remote}\trefs/heads/main"
        if "push" in args:
            assert args == (
                "-c",
                "push.followTags=false",
                "push",
                "--recurse-submodules=no",
                "origin",
                f"{new}:refs/heads/main",
            )
            writes.append(args)
            if not stale:
                remote = new
            return ""
        return allowed[args]

    monkeypatch.setattr(publisher, "command", git)
    for cmd, value in list(allowed.items())[:6]:
        allowed[cmd] = value + "\nunexpected"
        with pytest.raises(ValueError):
            publisher.push(new)
        allowed[cmd] = value
    assert not writes
    stale = True
    with pytest.raises(ValueError, match="remote main differs"):
        publisher.push(new)
    assert len(writes) == 1
    stale = False
    publisher.push(new)
    publisher.push(new)
    assert len(writes) == 2 and remote == new


def test_interrupted_upload_checks_all_remote_assets_and_download(publisher, tmp_path, monkeypatch):
    sha = "1" * 40
    assets = tmp_path / "release"
    assets.mkdir()
    for name in publisher.NAMES:
        (assets / name).write_bytes(name.encode())
    expected = publisher.inventory(assets)
    state = {}
    calls = []
    downloaded = []

    def refs():
        return sha, None if not state or state["draft"] else sha

    def check_download(folder):
        downloaded.append(publisher.inventory(folder))

    def gh(action, tag, *args):
        assert tag == publisher.TAG
        calls.append(action)
        if action == "create":
            assert not state and "--draft" in args
            state.update(
                tag_name=tag,
                name=publisher.TITLE,
                target_commitish=sha,
                body=args[args.index("--notes") + 1],
                html_url="local",
                assets=[],
                draft=True,
                prerelease=False,
            )
        elif action == "upload":
            assert state["draft"] and "--clobber" not in args
            for f in args:
                name = Path(f).name
                assert all(r["name"] != name for r in state["assets"])
                size, digest = expected[name]
                state["assets"].append(
                    {"name": name, "digest": digest, "size": size, "state": "uploaded"}
                )
                if len(state["assets"]) == 2:
                    raise OSError("interruption")
        elif action == "edit":
            assert args == ("--draft=false",) and len(state["assets"]) == 13
            state["draft"] = False
        else:
            assert action == "download" and not state["draft"]
            for p in assets.iterdir():
                shutil.copyfile(p, Path(args[-1]) / p.name)

    monkeypatch.setattr(publisher, "gh", gh)
    monkeypatch.setattr(publisher, "refs", refs)
    monkeypatch.setattr(
        publisher, "lookup", lambda: json.loads(json.dumps(state)) if state else None
    )
    monkeypatch.setattr(publisher, "check_release", check_download)
    with pytest.raises(OSError, match="interruption"):
        publisher.publish(sha, assets, expected)
    original = state["assets"][0].copy()
    for edit in ({"digest": None}, {"size": 10000}, {"name": "extra"}, {"state": "starter"}):
        state["assets"][0] = {**original, **edit}
        with pytest.raises(ValueError, match="asset"):
            publisher.publish(sha, assets, expected)
        assert calls == ["create", "upload"]
    state["assets"][0] = original
    publisher.publish(sha, assets, expected)
    publisher.publish(sha, assets, expected)
    assert downloaded == [expected, expected]
    assert calls == ["create", "upload", "upload", "edit", "download", "download"]


def test_refuse_existing_tag_at_another_commit(publisher, monkeypatch, tmp_path):
    monkeypatch.setattr(publisher, "refs", lambda: ("a" * 40, "b" * 40))
    with pytest.raises(ValueError, match="tag differs"):
        publisher.publish("a" * 40, tmp_path, {})
