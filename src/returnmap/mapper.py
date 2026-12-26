"""Single-writer streaming engine. All state visible across restarts commits per frame."""

from __future__ import annotations

import base64
import math
import sqlite3
from collections import OrderedDict
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from . import appearance, registration
from .geometry import angle, inverse, rigid
from .model import Frame, disk_bytes, peak_rss
from .store import Store, checksum, pack
from .vision import Estimate, choose_anchors, compare, match, observe, track

# This marker replaces the cached level number and lives only until eviction.
# The payload is level 1. A normal-pressure request cannot recover a finer copy.
_COARSE_ONLY = object()


def elapsed(t0):
    return (perf_counter() - t0) * 1000


def fingerprint(frame):
    other = frame.depth if frame.depth is not None else frame.right
    info = (asdict(frame.camera), frame.rgb.shape, other.shape, str(other.dtype))
    return checksum(
        pack(info).encode(), np.ascontiguousarray(frame.rgb), np.ascontiguousarray(other)
    )


def assess(est, camera):
    if est is None:
        return "no_match"
    limit = 0.32 if camera.baseline else 0.15
    if est.overlap < 0.26 or est.support < 0.43 or est.conflict > limit:
        return "conflict"
    return "verified"


def _evidence(page, estimate):
    return {
        "page": page,
        "inliers": estimate.inliers,
        "tried": estimate.tried,
        "overlap": estimate.overlap,
        "support": estimate.support,
        "conflict": estimate.conflict,
        "occluded": estimate.occluded,
        "missing": estimate.missing,
        "median_px": estimate.median_px,
        **({"projected": True} if estimate.projected else {}),
    }


def _guided_status(est, camera):
    if est is None:
        return "no_match"
    # The extra pass requires substantial independent support. Only allow a
    # limited amount of foreground occlusion after a clear viewpoint change.
    if est.overlap < 0.45 or est.support < 0.50:
        return "conflict"
    if assess(est, camera) == "verified":
        return "verified"
    moved = angle(est.pose) > 0.08 or np.linalg.norm(est.pose[:3, 3]) > 0.1
    if (
        moved
        and not camera.baseline
        and est.conflict <= 0.24
        and est.occluded <= 0.20
        and est.missing <= 0.075
    ):
        return "verified"
    return "conflict"


def _search(store, obs, *, before, limit, diagnostics, guided):
    cfg = store.cfg
    candidates = store.shortlist(obs.signature, limit or cfg.candidates, before=before)
    accepted = []
    strongest = None
    if diagnostics is not None:
        diagnostics["searched"] = len(candidates)
    rejected = "no_match"
    for page in candidates:
        anchors, cam, probe = store.anchors(page)
        estimate = match(anchors, cam, probe, obs, cfg, guided=guided)
        status = _guided_status(estimate, obs.camera) if guided else assess(estimate, obs.camera)
        if status == "verified":
            accepted.append((page, estimate, store.pose(page) @ estimate.pose))
        elif status == "conflict":
            rejected = status
            if strongest is None or strongest.inliers < estimate.inliers:
                strongest = estimate
                if diagnostics is not None:
                    diagnostics["evidence"] = _evidence(page, estimate)
    if not accepted:
        return None, rejected
    accepted.sort(key=lambda item: -item[1].score)
    best = accepted[0]
    if diagnostics is not None:
        diagnostics["evidence"] = _evidence(best[0], best[1])
    for rival, other, pose in accepted[1:]:
        if other.score < best[1].score * 0.8:
            break
        delta = inverse(pose) @ best[2]
        if (
            np.linalg.norm(delta[:3, 3]) > (2.5 if obs.camera.baseline else 0.45)
            or angle(delta) > 0.26
        ):
            if diagnostics is not None:
                diagnostics["rival"] = _evidence(rival, other)
            return None, "ambiguous"
    return best, "verified"


def retrieve(store, obs, *, before=None, limit=None, diagnostics=None, guided=False):
    """Only an unsuccessful, unambiguous first pass may trigger guided matching."""
    result, reason = _search(
        store, obs, before=before, limit=limit, diagnostics=diagnostics, guided=False
    )
    if not guided or result is not None or reason == "ambiguous":
        return result, reason
    second = {}
    result, rejection = _search(
        store,
        obs,
        before=before,
        limit=min(64, 2 * (limit or store.cfg.candidates)),
        diagnostics=second,
        guided=True,
    )
    if diagnostics is not None:
        diagnostics["guided_checks"] = second.pop("searched")
        diagnostics.update(second)
    return result, reason if rejection == "no_match" else rejection


def refine_verified(store, obs, page, seed, data):
    """Keep the accepted estimate if the local proposal fails an independent depth check."""
    proposal = registration.align(obs, seed, data, store.cfg)
    if proposal is seed:
        return seed, {"applied": False, "reason": "no_improvement"}
    _, camera, probe = store.anchors(page)
    check = Estimate(proposal, 0, 0, 0.0)
    compare(probe, camera, obs, check)
    if assess(check, obs.camera) != "verified":
        return seed, {"applied": False, "reason": "probe_conflict"}
    change = inverse(seed) @ proposal
    return proposal, {
        "applied": True,
        "translation_m": float(np.linalg.norm(change[:3, 3])),
        "rotation_rad": angle(change),
        "overlap": check.overlap,
        "conflict": check.conflict,
        "support": check.support,
    }


def _adjacent(store, page, local):
    """Consecutive IDs count only when connected by a direct parent edge."""
    if store.cfg.pages < 2:
        return []
    neighbors = []
    if store.parent(page) == page - 1:
        neighbors.append(page - 1)
    if store.scalar("SELECT parent FROM poses WHERE id=?", (page + 1,)) == page:
        neighbors.append(page + 1)
    to_page = inverse(store.pose(page))
    candidates = []
    for neighbor in neighbors:
        relative = to_page @ store.pose(neighbor)
        delta = inverse(local) @ relative
        distance = np.linalg.norm(delta[:3, 3]) + 3 * angle(delta)
        candidates.append((distance, neighbor, relative))
    return sorted(candidates)[: store.cfg.pages - 1]


def _query(path, frame, refine, guided, render, context=False):
    with Store(path, readonly=True) as store:
        obs = observe(frame, store.cfg)
        if guided is None:
            guided = store.cfg.policy == "guided"
        if refine is None:
            refine = store.cfg.policy == "refined"
        # A writer can correct page transforms while a second process localizes.
        # Read the search, pose and selected payload at one committed revision.
        store.db.execute("BEGIN")
        diagnostics = {}
        match_, status = retrieve(store, obs, diagnostics=diagnostics, guided=guided)
        if match_ is None:
            return {"status": status, "page": None, "pose": None, **diagnostics}, None
        page, est, world = match_
        local = est.pose
        level = 0
        if refine or render:
            data = store.level(page)
            if not len(data) and render:
                level, data = 1, store.level(page, 1)
        if refine and not level:
            local, diagnostics["alignment"] = refine_verified(store, obs, page, local, data)
            world = store.pose(page) @ local
        result = {
            "status": status,
            **diagnostics,
            "page": page,
            "pose": world.tolist(),
            "inliers": est.inliers,
            "conflict": est.conflict,
            "overlap": est.overlap,
        }

        if not render:
            return result, None

        # Do not block a writer while projecting. A later payload is usable
        # only if the same connection still sees the original database version.
        neighbors = _adjacent(store, page, local) if context and len(data) else []
        revision = store.scalar("PRAGMA data_version") if neighbors else None
        store.db.rollback()
        start = perf_counter()
        image = appearance.render_page(obs.camera, local, data)
        result.update(
            camera=asdict(obs.camera),
            page_level=level if len(data) else None,
            appearance_bytes=data.nbytes,
        )
        del data
        if context:
            result["primary_fidelity"] = image.compare(obs)
            result["context"] = []
            result["context_interrupted"] = False
            image.supplemental = np.zeros_like(image.measured)
            for _, pid, relative in neighbors:
                with store._snapshot():
                    if store.scalar("PRAGMA data_version") != revision:
                        result["context_interrupted"] = True
                        break
                    extra = store.level(pid)
                if len(extra):
                    info = appearance.extend(obs.camera, local, image, relative, extra)
                    result["context"].append(dict(info, page=pid, appearance_bytes=extra.nbytes))
                del extra
            result["context_pixels"] = int(np.count_nonzero(image.supplemental))
            result["supplemental_fidelity"] = replace(image, measured=image.supplemental).compare(
                obs
            )
        result.update(fidelity=image.compare(obs), render_ms=elapsed(start))
        return result, image


def locate(path, frame, *, refine=None, guided=None):
    """Read-only localization from a fresh segment. A refusal has no invented pose."""
    return _query(path, frame, refine, guided, False)[0]


def locate_and_render(path, frame, *, refine=None, guided=None, context=False):
    """Return a read-only receipt and a Render, or (refusal, None).

    The render is at working resolution. Use image.measured to distinguish unsupported
    pixels. With context=True, image.supplemental marks gaps filled by
    adjacent measured pages. Neither mode loads appearance on a refusal.
    """
    return _query(path, frame, refine, guided, True, context)


class Mapper:
    """Process one frame at a time. Use Live for a bounded nonblocking input queue."""

    def __init__(self, path, config=None, *, codec=None):
        self.store = Store(path, config, codec=codec)
        self.cfg = self.store.cfg
        self.cache = OrderedDict()
        self.previous = self.page = self.local = None
        last = self.store.last_event()
        self.last = last[0] if last else 0
        self.segment = last[1] if last else 1
        self.since_page = 0
        self.evictions = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.store.close()

    def begin_segment(self):
        """Forget motion continuity, allow a reset clock, and require global verification."""
        self.previous = self.local = self.page = None
        self.segment += 1
        self.since_page = 0

    def correct(self, page, pose, *, fixed=None):
        with self.store.write():
            return self.store.correct(page, pose, fixed=fixed)

    def render(self, camera, pose):
        if camera.width > self.cfg.width or camera.height > self.cfg.height:
            raise ValueError("render exceeds configured working resolution")
        return appearance.render(
            camera, rigid(pose), ((self.store.pose(k), v[1]) for k, v in self.cache.items())
        )

    def _departed(self, page, fixed, target, world, relative, obs):
        """Check the purported return against both odometry and the independent loop fit."""
        to_target = inverse(self.store.pose(target))
        prediction = to_target @ world
        ranges = obs.probe["z"]
        depth = float(np.median(ranges[ranges > 0])) if np.any(ranges > 0) else 0.0
        margin = float(np.clip(0.16 * depth, 0.35, 3.0))
        distance = max(np.linalg.norm(relative[:3, 3]) * 1.25, np.linalg.norm(prediction[:3, 3]))
        rotation = max(angle(relative), angle(prediction))
        travelled = 0.0
        away = False
        previous = world[:3, 3]
        while page != fixed:
            node = self.store.pose(page)
            prior = to_target @ node
            travelled += np.linalg.norm(node[:3, 3] - previous)
            previous = node[:3, 3]
            away |= bool(
                np.linalg.norm(prior[:3, 3]) > distance + margin or angle(prior) > rotation + 0.35
            )
            page = self.store.parent(page)
        travelled += np.linalg.norm(self.store.pose(fixed)[:3, 3] - previous)
        mismatch = np.linalg.norm(prediction[:3, 3] - relative[:3, 3])
        return away and mismatch <= margin + 0.08 * travelled

    def _estimate(self, obs, frame_id, pressure, continuous):
        cfg = self.cfg
        newest = self.store.scalar("SELECT max(id) FROM poses")
        info = {"status": "lost", "reason": "no_match", "candidate": None, "correction": None}
        if len(obs.features) < cfg.min_inliers:
            info["reason"] = "insufficient_depth_or_texture"
            return None, None, None, info
        if newest is None:
            info.update(status="origin", reason="first_measurement")
            return None, np.eye(4), None, info
        est = None
        if self.previous is not None:
            est = track(self.previous, obs, cfg)
            if est is not None:
                compare(self.previous.probe, self.previous.camera, obs, est)
                nearby = np.linalg.norm(est.pose[:3, 3]) < 0.2 and angle(est.pose) < 0.12
                limit = 0.15 if nearby and not obs.camera.baseline else 0.52
                if (
                    est.background
                    and continuous
                    and nearby
                    and not obs.camera.baseline
                    and min(est.occluded, est.missing) > 0
                    and (angle(est.pose) > 0.01 or np.linalg.norm(est.pose[:3, 3]) > 0.02)
                    and 0.15 < est.conflict <= 0.23
                    and max(est.occluded, est.missing) <= 0.20
                    and est.inliers >= max(40, 0.5 * est.tried)
                    and est.median_px <= 2
                    and est.support >= 0.65
                    and est.overlap >= 0.70
                ):
                    world = self.store.pose(self.page) @ self.local @ est.pose
                    info.update(
                        status="tracked",
                        reason="partial_depth",
                        depth_warning=True,
                        motion_support=est.support,
                        motion_overlap=est.overlap,
                        motion_nearer=est.occluded,
                        motion_farther=est.missing,
                    )
                    return self.page, world, est, info
                if est.conflict > limit or est.overlap < 0.15 or est.support < 0.23:
                    info["reason"] = "conflict"
                    est = None
            if est is None:
                a, c, p = self.store.anchors(self.page)
                fallback = match(a, c, p, obs, cfg)
                if assess(fallback, obs.camera) == "verified":
                    info.update(status="tracked", reason="local_keyframe")
                    return self.page, self.store.pose(self.page) @ fallback.pose, fallback, info
        if est is None:
            best, status = retrieve(
                self.store, obs, diagnostics=info, guided=cfg.policy == "guided" and not pressure
            )
            if best is None:
                if status != "no_match" or info["reason"] != "conflict":
                    info["reason"] = status
                return None, None, None, info
            page, est, world = best
            info.update(status="relocalized", reason="verified", candidate=page)
            return page, world, est, info

        page = self.page
        base = self.store.pose(page)
        world = base @ self.local @ est.pose
        info.update(status="tracked", reason="odometry")
        if frame_id % cfg.search_every or pressure == 2:
            return page, world, est, info

        # Check against the local keyframe to limit incremental drift.
        a, c, p = self.store.anchors(page)
        direct = match(a, c, p, obs, cfg)
        if assess(direct, obs.camera) == "verified":
            gap = inverse(world) @ base @ direct.pose
            if (
                np.linalg.norm(gap[:3, 3]) < (0.7 if obs.camera.baseline else 0.1)
                and angle(gap) < 0.08
            ):
                world, est = base @ direct.pose, direct
                info["reason"] = "local_keyframe"
        if page <= cfg.pages + 1 or page != newest:
            return page, world, est, info
        best, status = retrieve(
            self.store,
            obs,
            before=page - cfg.pages - 1,
            limit=2 if pressure else cfg.candidates,
            diagnostics=info,
        )
        if not best:
            if status in ("ambiguous", "conflict"):
                info["candidate_rejected"] = status
            return page, world, est, info
        target, loop, corrected = best
        err = inverse(world) @ corrected
        residual = float(np.linalg.norm(err[:3, 3]))
        if angle(err) > 0.45 or residual > (20.0 if obs.camera.baseline else 1.5):
            info["candidate_rejected"] = "motion_conflict"
            return page, world, est, info
        delta = corrected @ inverse(world)
        fixed = self.store.common_ancestor(page, target)
        if not self._departed(page, fixed, target, world, loop.pose, obs):
            info["candidate_rejected"] = "departure_not_verified"
            return page, world, est, info
        count = self.store.correct(page, delta @ base, fixed=fixed, reason="verified_loop")
        info.update(
            status="loop",
            reason="verified",
            candidate=target,
            correction={
                "fixed": fixed,
                "last": page,
                "affected": count,
                "before_local": (inverse(self.store.pose(target)) @ world).tolist(),
                "translation_m": residual,
                "rotation_rad": angle(err),
            },
        )
        return target, corrected, loop, info

    def _mapping(self, obs, frame_id, page, world, info, cache, pressure, evaluate):
        cfg = self.cfg
        created = info["status"] == "origin"
        level = 1 if pressure else 0
        info.update(
            cold=False,
            evicted=None,
            conflicts=0,
            fidelity=None,
            render_ms=0.0,
            optimization_ms=0.0,
            page_io_ms=0.0,
            created=None,
        )
        if world is None:
            return None, None, None
        local = world if page is None else inverse(self.store.pose(page)) @ world
        if info["status"] == "tracked" and not info.get("depth_warning"):
            age = self.since_page + 1
            shift = float(np.linalg.norm(local[:3, 3]))
            turn = angle(local)
            moved = shift > (0.8 if obs.camera.baseline else 0.08) or turn > 0.08
            created = (
                (moved and age >= cfg.interval)
                or turn > 0.32
                or shift > (6.0 if obs.camera.baseline else 0.48)
            )
        if not created and page not in cache:
            info["cold"] = True

        def insert(key, actual, data):
            cache[key] = (actual, data)
            cache.move_to_end(key)
            if len(cache) > cfg.pages:
                removed, _ = cache.popitem(last=False)
                info["evicted"] = removed
                if cfg.policy == "prune":
                    self.store.set_level(removed, 0, np.empty(0, appearance.SPLAT))

        if not created:
            start = perf_counter()
            prior = cache.get(page)
            if prior is not None and prior[0] in (level, _COARSE_ONLY):
                cache.move_to_end(page)
            else:
                points = self.store.level(page, level)
                if level == 0 and not len(points):
                    # A pressure-loaded coarse copy remains valid after a
                    # failed promotion. The next request needs no disk reads.
                    points = prior[1] if prior is not None else self.store.level(page, 1)
                    insert(page, _COARSE_ONLY, points)
                else:
                    insert(page, level, points)
            info["page_io_ms"] = elapsed(start)
        if (
            cfg.policy == "refined"
            and info["cold"]
            and info["status"] == "relocalized"
            and not pressure
            and cache[page][0] == 0
        ):
            start = perf_counter()
            local, info["alignment"] = refine_verified(self.store, obs, page, local, cache[page][1])
            world = self.store.pose(page) @ local
            info["optimization_ms"] = elapsed(start)
        # Compare to the past only. Do this before adding the current page or fusing its pixels.
        if evaluate and cache and pressure < 2 and cfg.policy != "sparse":
            start = perf_counter()
            image = appearance.render(
                obs.camera, world, ((self.store.pose(pid), item[1]) for pid, item in cache.items())
            )
            info["fidelity"] = image.compare(obs)
            info["render_ms"] = elapsed(start)
        if created:
            start = perf_counter()
            rivals = ()
            if cfg.policy == "distinct":
                next_id = (self.store.scalar("SELECT max(id) FROM poses") or 0) + 1
                prior = self.store.shortlist(obs.signature, 2, before=next_id - 2)
                rivals = (self.store.anchors(pid)[0] for pid in prior)
            anchors = choose_anchors(obs, cfg, rivals)
            fine, coarse = appearance.build(obs, cfg, coarse_only=pressure > 0)
            info["optimization_ms"] = elapsed(start)
            start = perf_counter()
            page = self.store.new_page(frame_id, world, obs, anchors, fine, coarse, parent=page)
            insert(page, _COARSE_ONLY if level else 0, coarse if level else fine)
            info["created"] = page
            info["page_io_ms"] += elapsed(start)
            local = np.eye(4)
        elif (
            not pressure
            and not info.get("depth_warning")
            and cfg.policy not in ("paging", "sparse")
            and (frame_id % 3 == 0 or info["candidate"])
        ):
            start = perf_counter()
            tier, points = cache[page]
            level = 1 if tier is _COARSE_ONLY else tier
            data, conflicts = appearance.fuse(points, obs, local)
            info["conflicts"] = conflicts
            info["optimization_ms"] += elapsed(start)
            start = perf_counter()
            self.store.set_level(page, level, data)
            if level == 0:
                self.store.set_level(page, 1, appearance.reduce_level(data))
            cache[page] = (tier, data)
            info["page_io_ms"] += elapsed(start)
        return page, local, world

    def process(
        self,
        frame: Frame,
        *,
        backlog=0,
        wait_ms=0.0,
        dropped=0,
        pressure=0,
        evaluate=False,
        render_returns=False,
    ):
        """Synchronous ingest. A repeated last input returns the recorded receipt."""
        start = perf_counter()
        cfg = self.cfg
        if (
            pressure not in (0, 1, 2)
            or not 0 <= backlog <= cfg.queue
            or not (math.isfinite(wait_ms) and wait_ms >= 0 and dropped >= 0)
        ):
            raise ValueError("invalid pressure, wait, backlog or drop count")
        pressure = max(
            pressure,
            2
            if wait_ms >= 2 * cfg.latency_ms
            else int(wait_ms >= cfg.latency_ms or (backlog > 1 and backlog >= cfg.queue)),
        )
        frame.validate(cfg.input_pixels)
        digest = fingerprint(frame)
        last = self.store.last_event()
        if last and last[1] == self.segment and frame.time <= last[2]:
            if frame.time != last[2] or last[3] != digest:
                raise ValueError(
                    "nonmonotonic or conflicting input. Use begin_segment() for a new clock"
                )
            prior = next(self.store.trajectory(after=last[0] - 1))
            return dict(prior, duplicate=True)
        obs = observe(frame, cfg)
        prep = elapsed(start)
        cache = self.cache.copy()
        frame_id = self.last + 1
        try:
            with self.store.write():
                if (self.store.scalar("SELECT max(id) FROM events") or 0) != self.last:
                    raise RuntimeError("another writer advanced the map. Reopen before processing")
                stage = perf_counter()
                continuous = bool(last and last[1] == self.segment and frame.time - last[2] <= 0.25)
                page, world, est, info = self._estimate(obs, frame_id, pressure, continuous)
                info.update(
                    tracking_ms=elapsed(stage),
                    preprocessing_ms=prep,
                    pressure=pressure,
                    backlog=backlog,
                    wait_ms=wait_ms,
                    dropped=dropped,
                )
                page, local, world = self._mapping(
                    obs,
                    frame_id,
                    page,
                    world,
                    info,
                    cache,
                    pressure,
                    evaluate or (render_returns and info["candidate"] is not None),
                )
                if local is not None:
                    local = rigid(local)
                confidence = (
                    0.0
                    if est is None
                    else min(1.0, est.inliers / 60)
                    * (1 - est.conflict)
                    * math.exp(-est.median_px / 4)
                )
                if info.get("depth_warning"):
                    confidence = min(0.5, confidence)
                info.update(
                    match_local=local.tolist() if info["candidate"] else None,
                    inliers=est.inliers if est else 0,
                    conflict=est.conflict if est else None,
                    uncertainty=1 - confidence,
                    observed=float(np.mean(obs.depth > 0)),
                    camera=asdict(obs.camera),
                    support_mask=base64.b64encode(np.packbits(obs.probe["z"] > 0)).decode("ascii"),
                    resident_pages=len(cache),
                    resident_ids=list(cache) if cfg.pages <= 32 else None,
                    coarse_ids=[p for p, (level, _) in cache.items() if level]
                    if cfg.pages <= 32
                    else None,
                    appearance_bytes=sum(x.nbytes for _, x in cache.values()),
                    keyframe_bytes=obs.nbytes,
                    compute_ms=elapsed(start),
                )
                commit_start = perf_counter()
                self.store.db.execute(
                    "INSERT INTO events VALUES(?,?,?,?,?,?,?)",
                    (
                        frame_id,
                        self.segment,
                        float(frame.time),
                        digest,
                        page,
                        None if local is None else local.tobytes(),
                        pack(info),
                    ),
                )
                pending_disk_bytes = disk_bytes(self.store.path)
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", 0) == getattr(
                sqlite3, "SQLITE_FULL", 13
            ) or "disk is full" in str(exc):
                raise BufferError("map storage full. Frame rolled back") from exc
            raise
        commit_ms = elapsed(commit_start)
        self.cache = cache
        self.previous = obs if world is not None else None
        self.page, self.local, self.last = page, local, frame_id
        self.evictions += int(info["evicted"] is not None)
        self.since_page = (
            self.since_page + 1 if info["status"] == "tracked" and not info["created"] else 0
        )
        return dict(
            info,
            frame=frame_id,
            segment=self.segment,
            time=float(frame.time),
            page=page,
            pose=None if world is None else world.tolist(),
            duplicate=False,
            commit_ms=commit_ms,
            pending_disk_bytes=pending_disk_bytes,
            disk_bytes=disk_bytes(self.store.path),
            peak_rss_bytes=peak_rss(),
            latency_ms=elapsed(start) + wait_ms,
        )
