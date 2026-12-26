# Engine notes

Return Map uses a single SQLite file and a single writer. There is no service, downloaded model or training phase. Each new page has its own coordinate system, anchored at a keyframe. Local coordinates keep small details close to zero even when the camera has travelled a long distance.

## Observations and decisions

1. The input reader checks PNG and JPEG dimensions, decodes one pair and converts depth units. The engine fingerprints the pixels and calibration, reduces the frame to the configured working size and rescales the pinhole intrinsics. Stereo uses semi-global block matching on the rectified pair. Depth outside the configured interval stays invalid.
2. The previous frame supplies depth-backed ORB features. Pyramidal Lucas–Kanade tracks them forward and back. Metric PnP with RANSAC and nonlinear refinement estimates the camera transform. The active keyframe can re-anchor that estimate. A new map starts only with enough depth and texture. The first pose defines the world origin.
3. A lost camera, a reopened map or a fresh segment has to match an existing page. A thumbnail index proposes candidates. Bidirectional Hamming matches and a ratio test precede PnP. A separate depth grid then checks overlap, appearance support and contradictory ranges. Comparable scores at different estimated places cause abstention. Loss has no pose, adds no geometry and breaks the trajectory. There is no dead reckoning through an unsupported gap.
4. Keyframes are triggered by motion and age. Each page has an anchor array, a small depth and grey probe, a retrieval signature and two scales of appearance. Detailed samples are evicted least recently used. A cold return reads the destination page after localization. It does not require a full-world geometry load. A thumbnail scan uses blocks of 64 signatures, so retrieval work grows with map length even when the working set stays fixed.
5. New Gaussians have a measured centre, RGB, opacity, an isotropic metric scale and counts of supporting and conflicting observations. The coarser level has fewer samples and larger footprints. Compatible rays update color and centre with capped running weights. Large discrepancies increment conflict counts without moving the old surface to the new range. This is a sampled surface model. It does not optimize spherical harmonics or use a neural view synthesizer.

## Retention policies

| Policy | Localization | Appearance |
| --- | --- | --- |
| `balanced` | Spatial round-robin by response | Full local precision, periodic fusion |
| `distinct` | Same grid and slots with a penalty for descriptors seen in similar earlier keyframes | Same as balanced |
| `guided` | Balanced with a wider second search and geometric rematching on otherwise failed global relocalization | Same as balanced |
| `refined` | Balanced, then bounded color and depth alignment on verified cold relocalization | Same as balanced |
| `compact` | Balanced | Half-precision local coordinates and scale, same sample quota |
| `paging` | Strongest responses | Plain LRU, no further fusion |
| `prune` | Balanced | Drop low texture samples and discard fine detail at eviction |
| `sparse` | Balanced | No appearance |

The equal-cost anchor experiment changes only the anchors on copies of a common map. Whole-journey paging and balanced comparisons also vary fusion. The policies are local controls, independent of named external systems.

The optional `--filter-color` flag on replay works with a retention policy. It averages the initial RGB value with a 3 × 3 Gaussian kernel at standard deviation 0.9 pixels. A single missing depth or a range spread larger than 4 cm plus 5% of the nearest depth (14% on stereo) keeps the original central sample. Depth, support, alpha, center, sample count and update weights are unchanged. The temporary neighborhood images use the preprocessing allocation. This step is skipped when only a coarse page is admitted. It cannot fill holes.

## Guided search after a refusal

`return-map locate MAP SEGMENT --guided` first runs the usual search. A verified pose or an ambiguity ends that search. If no candidate verifies, a second pass may examine twice as many thumbnails, up to 64. It uses a smaller set of reliable correspondences to propose a transform. That seed cannot be accepted. It predicts where to find further mutual descriptor matches with compatible depth. A second robust fit must meet the full inlier requirement and pass an independent probe test. No second vocabulary, image or feature array is stored.

At a configured quota of 64 or fewer anchors, a valid seed can also guide a local match when mutual expansion fails. The step searches within 4.5 pixels of each projected anchor, filters incompatible depth and rejects Hamming distances over 72. A query feature can vote only once. The final fit still needs the full inlier quota, extent test and independent probe check. The implementation considers one projected landmark at a time and leaves the stored page unchanged. The evidence panel identifies a projected fit.

Foreground occlusion can change with viewpoint. The guided pass needs at least 45% overlap and 50% combined color and depth support. With a displaced RGB-D camera, it can accept up to 24% total depth disagreement only when at most 20% is nearer than expected and at most 7.5% is behind a predicted surface. Stereo keeps its original depth gate. The inspector shows these two types of evidence separately. A changed or repetitive scene can still mislead both passes.

Use `--policy guided` for the same fallback during streaming relocalization. It sits outside routine odometry and loop proposals, and is disabled under queue pressure. Wider search trades more verification time for a chance to recover without adding retained observations. Use `--no-guided` to restrict a read-only query to the first pass.

## Stereo motion

The optional `--stereo-flow` or `Config(stereo_flow=True)` initializes a small left-to-right patch search at the estimated disparity of each sparse feature. A failed track, high patch residual, vertical displacement of at least half a pixel or a disparity change of at least one pixel preserves the original range. The dense disparity image, occlusion probe, feature count and record layout stay unchanged. A page can still differ if odometry changes the selected keyframes.

Temporal PnP starts from the usual RANSAC and least-squares estimate. Up to four reweighted updates use a Cauchy loss with a 0.7 pixel scale. An increasing cost, singular system or large update stops refinement. The extent, inlier, reprojection and depth checks still apply. This adds transient work within the preprocessing and optimization reservations. It stores no right image after processing and no additional descriptor per anchor.

## Moving foreground

For registered RGB-D input, `--background-flow` or `Config(background_flow=True)` tries the farther half of forward/backward-consistent optical tracks first. The full fit remains available when that estimate fails. This favors a distant static background when a closer object fills the camera. Distant surfaces can also move. The method can be less accurate on ordinary scenes and has no effect on stereo.

A nearby background fit with a time separation of at most 250 ms can still report a pose at 15–23% depth disagreement. Both nearer and farther conflicts must occur, neither above 20%. The fit requires at least 40 inliers and half the attempted matches, no more than two pixels median reprojection error, at least 70% probe overlap and 65% combined support. It needs measured motion over 2 cm or 0.01 radians. The receipt flags `depth_warning`, floors pose uncertainty at 50% and skips both page creation and fusion. The viewer shows **Motion uncertain**. A new segment, restart or previous loss still requires normal place verification. Ignore warning poses for applications that cannot tolerate this risk.

## Direct alignment on a return

Use `return-map locate MAP SEGMENT --refine` to try local refinement on a read-only query. Use `--policy refined` when creating a map to also enable it in streaming mode after loss or restart. Both start with the exact same candidate verification as balanced. A rejected or ambiguous place never reaches alignment. The optional step has no effect on ordinary tracking or graph corrections.

For a cold global reacquisition, reuse the full-resolution page about to enter RAM. Sample at most 1,024 Gaussian centres within the existing optimization allocation. A constant stride can alias a grid of features, so the sample locations vary deterministically within equally spaced bins. Ignore centres with more conflicts than support, invalid measurements and points outside the camera. Robust intensity residuals use a median brightness offset. Depth gradients near discontinuities are excluded from the range term. Solve six damped normal equations for a local rotation and translation update at most four times, stopping if the clipped residual rises. The movement limit is 6.5 cm on registered depth or 50 cm on stereo, with a rotation limit of 0.045 radians. The stored depth and intensity probe must still verify the proposal.

Pressure, a missing fine page or too little support leaves the verified seed pose intact. The recorded alignment result includes the displacement and final disagreement. Inlier counts and proposal diagnostics refer to the sparse seed. No optimizer state is saved per Gaussian. Extra work is reported under optimization time. The additional temporary arrays share the optimization workspace, so measured peak RSS can still differ.

## Budgets and pressure

`Config().plan` is a byte ledger. Use `return-map inspect MAP` to see the actual saved reservations. The default limit is 96 MiB. Explicit reservations, including estimated native scratch, total about 82.5 MiB at the initial settings. Peak process RSS is measured separately. Python, shared libraries, codec internals, native allocator retention and OS caches make those numbers different. This is admission control, not an OS memory sandbox.

| Reservation | Allocation rule |
| --- | --- |
| Ingress and decoding | 10 bytes per maximum input pixel, plus seven per queued pixel per slot |
| Preprocessing | 100 bytes per working pixel for color, depth, matching and estimated native workspace |
| Tracking and keyframes | 16 bytes per working pixel plus feature storage. The writer retains one previous observation |
| Localization | Four anchor arrays plus a fixed search block allowance. Each anchor is 44 bytes |
| Appearance | Page slots × splat quota × 22 bytes, or 14 for compact |
| Optimization | Per-feature solve scratch and per-splat fusion scratch. Loop interpolation streams transforms |
| Rendering | 160 bytes per working pixel plus 256 per splat. An oversized public render fails before allocation |
| Storage | SQLite cache, transient page buffers and a fixed allowance. The live worker commits synchronously. No unbounded background flush queue |

```sh
return-map replay pairs/journey.jsonl small.rmap --fit --memory-mib 48 --pages 2 --queue 1
return-map inspect small.rmap
```

`--fit` keeps the requested aspect ratio to integer rounding and lowers working resolution. It does not change the input ceiling, page count, anchor quota or number of slots. If the smallest supported working size cannot fit, initialization fails. `--input-pixels` can reduce ingress reservations for smaller known sensors. With no fit request the configured reservations must already fit. Enormous changes in input aspect ratio may require a different working box.

The CPU renderer projects one page at a time. It keeps the full nearest-depth, scale, value and accumulation arrays. The first nonempty Gaussian bin goes directly into the output. Other bins use a 48-row strip with up to nine halo rows at each edge. Halo rows affect the core but are never counted twice. For 480 × 360, the explicit float filter scratch is at most 760,320 bytes instead of two 4,147,200-byte canvases. This excludes selected indices, gathers and internal OpenCV allocations. The conservative reservation above stays unchanged.

The live queue rejects the newest submission when full. Reaching capacity with at least two waiting frames or waiting one latency target selects coarse pages, suppresses fusion and reduces periodic loop candidates. Waiting two targets also skips optional rendering and periodic loop search. Recovery after loss still needs verification. The next input can return to normal once the queue drains. A synchronous integrator can explicitly pass `pressure=1` or `pressure=2`. A deadline miss is observable and is never treated as a dropped sample.

A page created under pressure can have only a coarse payload. While it is resident the cache remembers that no finer copy exists. Fusion still writes the coarse level. Eviction drops this information. A page temporarily demoted under pressure can return to its recorded fine level when the queue clears. A failed promotion does not trigger more reads until eviction.

The database reserves 45% of `disk_mib` for committed pages, leaving space for the rollback journal and overhead. A full database raises `BufferError` and rolls back the frame. Archive a snapshot and start a new map if necessary. Disk growth, map lookup time and correction time are not constant. The browser, snapshot creation, benchmark traces, callers' arrays and futures retained by callers have separate memory and disk costs.

## Corrections and notes

```python
from returnmap import Mapper

with Mapper("station.rmap") as engine:
    note = engine.store.annotate(1, [0.1, 0.37, 3.45], "Kiosk")
    pose = engine.store.pose(2).copy()
    pose[0, 3] += 0.02
    moved = engine.correct(2, pose, fixed=1)
    print(moved, list(engine.store.annotations()))
```

Supply a rigid 4 × 4 camera-to-world matrix. With no fixed page the named page and its descendants move rigidly. A supplied fixed page must be a strict ancestor. The engine distributes a rigid residual using shortest-arc rotation and linear translation along that parent path. Side branches move with their attachment point. Other branches of the fixed page stay unchanged.

For an automatic loop, the verified historical view and motion prediction provide the endpoint residual. Their common ancestor stays fixed. A parent-path pose must have moved farther away or turned farther from the matched view. Excessive disagreement with the predicted motion rejects the loop. Each update changes pose rows and the correction log in one transaction. The traversal walks indexed parent links. Local Gaussian, anchor, annotation and frame payloads stay untouched. Resolve poses on read through `Store.trajectory()` and `Store.annotations()`. This is a tree correction, with no global bundle adjustment or robust multi-loop graph solve. A bad closure can still distort a map.

### Inspect a loop

```sh
python examples/loop.py work/loop
```

Open `work/loop/loop.html`. Use **Next loop** with **Trajectory** enabled in Orbit or Top. An amber ring marks the predicted camera center and a mint dot marks the verified center. The evidence panel shows the translation, rotation and affected branch. Because subsequent corrections move both markers with the target page, their separation is independent of the final world frame. This is an adjustment to the online estimate. Accuracy needs a separate reference.

The example uses a generated out-and-back walk, pins an annotation to a measured point at the turn, and checks that it follows its corrected page after reopening. The map stores positions in metres. The example reports the annotation displacement in millimetres. The button is hidden when the snapshot has no recorded loop event.

## Persistence and viewing

Every processed frame, including a loss, has a timestamped receipt in the transaction that modified its map. SQLite uses full synchronous commits and a rollback journal. Reopen with a writer after an unclean exit so SQLite can recover any hot journal. Retry the last exact sample if its receipt is uncertain. The engine checks both timestamp and a digest of calibration and pixels. A different sample at the same timestamp fails. The previous optical-flow frame is deliberately transient. The next new observation has to relocalize.

`return-map check` reads a consistent snapshot, one receipt and one page at a time. It checks SQLite and foreign keys, frame continuity, timestamps within segments, receipt and coverage structure, page origins, thumbnail dimensions, finite range samples, geometry and anchor checksums, transforms and annotations. It cannot detect every plausible but incorrect measurement or recover missing image data. It is not authentication against intentional tampering. Use trusted maps only. A portable `.rmap` is a transactionally consistent backup and contains potentially sensitive visual information, trajectory and notes. A PLY export streams the best stored level of each page in world coordinates. CSV includes missing poses as empty matrix fields. File exports do not overwrite a destination. The writer finishes a private sibling file, syncs it and creates the requested name with an exclusive hard link. A portable map also passes the full integrity check before publication. Use a filesystem that supports hard links. A crash can leave a private `.return-map-*` temporary file. The completed name never refers to a partially written file. Durability of the directory entry after power loss depends on the filesystem. JSONL traces are intentionally streamed and can end in a partial line after interruption.

`return-map export MAP report.html` produces a self-contained viewer with at most 54,000 sampled splats, 4,096 timeline entries and 128 annotations. The software rasterizer caps a view at 2.2 million pixels. It is an exploratory preview with a separate display budget. Its colors are not the numerical reference renderer used for PSNR. `return-map serve MAP` serves read-only snapshots on the local loopback interface. Reload for new commits.

**Memory** uses the recorded cache membership for each frame. It colors the selected page mint, other resident pages blue and evicted pages grey. **RAM only** works with any layer. These controls hide pages that had yet to be created, but the displayed coordinates and appearance are final. This allows inspecting a correction across the same trajectory. It cannot reproduce an earlier version of the geometry. Snapshots of older maps without this history and configurations with more than 32 cache slots disable both controls. The inspector distinguishes samples at coarse resolution. A sparse map can have cache entries and no splats.

The inspector separates the accepted pose from the candidate. A rejected page can have many feature inliers. Its depth disagreement is the fraction of overlapping probes whose observed and predicted ranges conflict. Support requires both compatible depth and similar intensity. A tied candidate in a different place is identified as a rival. A lost frame has no world pose even when a proposed page is listed.

For long timelines, the overview strip still includes every processed frame. Each small interval records losses, cold returns, evictions and the highest backlog. Detail selection reserves both endpoints, then prioritizes loops, returns, conflicting matches, loss boundaries and evictions. Only up to 4,096 receipts are inspectable in a standard snapshot. Arrow keys step between those frames. The track breaks across a loss even if the frame that went missing was omitted from the sample. Use CSV for the complete trajectory.

Unknown pixels remain transparent outside measured splat footprints. Local filtering around a measured point can cover adjacent pixels. No free-space guarantee follows from an empty patch. The map contains no inferred solid surface across an unseen room. Confidence and disagreement are heuristic diagnostics, not calibrated error probabilities.


## Check an interrupted writer

Once the writer has stopped, keep the database and its sibling rollback journal together. From a source checkout with Return Map installed, run the following on a trusted map. Provide the original recording in the interrupted segment's clock and a new private output directory.

```sh
python scripts/check_restart.py stopped.rmap pairs/journey.jsonl work/restart-check
```

The check copies the files, attempts a read-only lookup and lets SQLite recover the copy if required. It replays the last durable observation, requires that the map's bytes remain identical, commits the following pair, closes the writer and verifies the new pair is now a duplicate. It needs at least one subsequent pair. This check does not repair media corruption or back up an active writer. For continuing an import use `--resume` as described in the [input guide](INPUTS.md).


### Force an interrupted geometry update

From a checkout on a filesystem that supports SQLite rollback journals, use a **new private directory**. The diagnostic creates a disposable database. Its only input is a recording.

```sh
python scripts/check_interruption.py lounge "$lounge" work/crash-lounge
python scripts/check_interruption.py kitti "$kitti09" work/crash-kitti
```

The child commits 17 frames, checks the map and records its file digest. On frame 18, a two-page SQLite cache forces the uncommitted geometry update to spill to the database. A temporary trigger terminates only the child immediately after it inserts the receipt, inside the transaction. The test requires changed database bytes and a [hot rollback journal](https://www.sqlite.org/lockingv3.html#dealing_with_hot_journals). A read-only open of the copy must fail. The writable open must restore the exact earlier file bytes. The last committed input must be a duplicate. The next input must commit once and be recognized as a duplicate on the next restart. The original interrupted database and journal remain together for inspection.

The test fails if the chosen recording does not produce a spill. It exercises process interruption with a deliberately small database cache. It cannot establish durability after media failure, loss of the journal or sudden power loss.
