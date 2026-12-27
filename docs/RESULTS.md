# Recorded results for Return Map

The study covers eight recordings with 32,040 input pairs. **91 of 93 planned groups produced scores**, including 179 journey runs. Two 0.4 Hz Bedroom groups stopped early. Their [shared prefix](#what-survived-the-interruption) has a separate diagnostic and earns no completion credit.

Build the interactive report with `python scripts/report.py docs/results.json results.html`, or open `results.html` from the [release package](RELEASE.md#what-to-open).

Return Map can recover an evicted place on these recordings. **At 64 anchors per page, a second search pass recovered more withheld views than any of the tested anchor selectors alone on the two primary routes.** The map occupied the same bytes. Wider queries took longer and read more appearance data. Peak process memory rose on three of four recordings.

Use the [offline report](RELEASE.md#what-to-open) to inspect individual methods. The [aggregate measurements](results.json) contain the frozen input identities, historical code revisions, failed trials and all score denominators. See [how to reproduce them](BENCHMARKS.md) and the [evaluation protocol](PROTOCOL.md). The station example is separate and generated.

## Recommendations

| Goal | Starting point | Evidence and limit |
| --- | --- | --- |
| Stream a recording | Default spatially balanced anchors | Distinct retention tied the primary test and lost four harder views in aggregate |
| Find a place after loss | `locate --guided` | More verified returns at a fixed stored cost. Allow time for a second search. A later KITTI 09 match was wrong |
| See more after a return | Add `--context --render view.png` | Original measurements stay intact. Adjacent pages can add lower-fidelity pixels. Inspect the alpha mask |
| Fit smaller storage | `replay --policy compact` | Smaller payloads with some precision loss. SPZ saves more disk but needs an external library |
| Investigate moving people or stereo drift | Try `--background-flow` for RGB-D or `--stereo-flow` for rectified pairs | Each improved some routes and made others worse |

These are recorded CPU experiments. A completion pass measures continuity, and an accepted return can be wrong. A 96 MiB working reservation does not enforce a 96 MiB process ceiling. The 10 Hz trials failed on this host. There is no measured GPU memory figure or live navigation claim.

## Leave, evict and return

The [Lounge regression](BENCHMARKS.md#recorded-regression) builds a catalog from 750 even-numbered observations with three appearance slots. It checks every stored input against the recording. Seventy-two pages were evicted. The three probes start without a motion prior.

| Zero-based input | Highest thumbnail match | Decision | Relative error at accepted page | Measured pixels |
| ---: | ---: | --- | ---: | ---: |
| 2,845 | 48 | Refused lookalike | — | 0 |
| 907 | 48 | Recovered 48 | 2.69 mm, 0.15° | 156,222 |
| 1,925 | 67 | Recovered 72 after a departure | 7.19 mm, 0.94° | 124,414 |

The closest catalog camera to the lookalike was 2.57 m away in the estimated reference. In a new live segment, the lookalike created a loss receipt. Frame 907 then recovered page 48. Repeating that input before and after restarting preserved the two new receipts. The original catalog remained byte-identical. These cases were selected for regression testing after inspecting the recordings. They cannot estimate a false-positive rate.

## Does distinguishing similar places help?

Hold the poses, thumbnails, range probes, appearance and page selection fixed. Replace only the retained descriptors. The distinct selector discounts observations that recur in visually similar earlier pages. It stores no extra dictionary. The response control ranks ORB detections by strength. The balanced method distributes them across cells.

| Retained slots and query offset | Views | Response | Balanced | Distinct |
| --- | ---: | ---: | ---: | ---: |
| 240, next odd neighbor, development | 41 | 41 | 41 | 41 |
| 240, next odd neighbor, primary evaluation | 185 | 185 | 185 | 185 |
| 64, five frames later, development | 42 | 31 | 24 | 28 |
| 64, five frames later, primary evaluation | 185 | 136 | 136 | 132 |

Development combines TUM RPY and Karlsruhe, where the latter supports only a 7 m navigation proxy. Primary evaluation combines Lounge and KITTI 09. The easier condition reached a ceiling. In the harder primary comparison 123 views passed both balanced and distinct selection, 13 passed only balanced, 9 only distinct and 40 neither. Distinct gained on the harder TUM sequence but failed the predeclared adoption rule. Both the quota and viewpoint change between conditions, so compare columns within a row.

The easy scores concealed a failure on a later approach. On the two later KITTI 09 opportunities all three 240-slot methods accepted poses outside the 3 m limit. The balanced errors were 3.65 m and 3.96 m. A second image-based consistency check does not supersede the reference. Two wrong accepts remain in each method's record.

## What a second search buys

All searches below used one shared catalog per route with 64 anchors per page. The first pass tests a small descriptor shortlist. A second pass can add mutually consistent pairs and then locally projected correspondences. An ambiguous first pass stops the search. Each held view is five frames beyond the page origin and was excluded from mapping.

| Route | Held views | One pass | Mutual expansion | Guided with projection | Later opportunities recovered, one pass → guided |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lounge | 72 | 55 | 68 | 69 | 0 → 1 of 4 |
| KITTI 09 | 113 | 81 | 105 | 108 | 0 → 0 of 2 |
| Bedroom | 46 | 46 | 46 | 46 | 3 → 8 of 17 |
| KITTI 05 | 149 | 90 | 131 | 134 | 17 → 23 of 34 |
| TUM XYZ | 12 | 12 | 12 | 12 | No opportunities |
| Walking RPY, repaired prefix | 19 | 10 | 13 | 14 | No opportunities |

The extra projection recovered four more views across the first three routes without displacing an earlier success. Both wider variants accepted one incorrect later pose on KITTI 09. On the additional KITTI 05 recording the map held 428,032 anchor bytes and 22,625,768 appearance bytes. There were 139 sampled later views, including 34 near a cold page following a departure. All modes refused all 76 distant probes, including the 20 closest visual lookalikes by thumbnail rank. Adjacent frames can describe the same visit. Zero errors on these negatives cannot establish general reliability.

On a **different 240-anchor test** the wider search recovered 5 of 7 later Lounge opportunities, up from 2. All three gains came from the approach used to diagnose the failure. The other four stayed at 2 of 4. Mean coverage over all 300 probes rose from 0.82% to 1.80%, while coverage conditioned on a correct cold match fell from 81.9% to 67.5%. The p95 search time rose from 3.93 to 9.67 seconds. Both methods refused all 33 distant probes.

## Recognition and rendering together

The underlying study isolates search from display. On KITTI 05, guided single-page rendering covered 61.2% of valid depth across the 149 withheld queries. Adding up to two adjacent pages reached 84.7%. Of 134 correct cold views, 130 gained support. The single-page pose, color, depth, support and uncertainty on original pixels remained unchanged. Mean PSNR on the new area alone was 18.28 dB. The new area carries a separate mask and reduced confidence.

This follow-up at `3732702` compares complete public camera requests. Each row uses the same catalog in both modes. The left value uses one pass and one page. The right uses guided search with context. Both repeats ran in fresh workers with reversed order. All 1,520 responses across 380 unique inputs were checked for equal per-mode decisions and pixels on repeat.

| Route | Correct cold views | Coverage | PSNR, dB | p95, s | Mean CPU, ms | Peak RSS, MiB | Read, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lounge | 55 → 69 of 72 | 68.2 → 92.5% | 24.95 → 24.53 | 3.31 → 5.78 | 73.8 → 166.5 | 58.08 → 61.89 | 6.9 → 25.7 |
| KITTI 09 | 81 → 108 of 113 | 54.4 → 90.5% | 22.59 → 21.37 | 4.07 → 6.44 | 88.0 → 147.9 | 50.06 → 51.86 | 9.2 → 36.6 |
| KITTI 05 | 90 → 134 of 149 | 42.7 → 84.7% | 20.81 → 19.55 | 3.27 → 4.89 | 81.2 → 136.6 | 50.63 → 54.28 | 10.3 → 45.6 |
| Bedroom | 46 → 46 of 46 | 96.9 → 99.5% | 25.05 → 24.92 | 3.32 → 6.68 | 75.4 → 146.6 | 65.33 → 62.44 | 5.6 → 15.9 |

Each mode gets zero coverage credit on refusal, error or a warm result. PSNR averages only correct cold views and only the pixels with support. As more surfaces and cameras enter that average, the comparison changes. The extra area sometimes increases error. Wall-time percentiles and CPU averages include decoding, lookup, reopening the map and rendering for all attempts. Peak RSS is the larger process peak of the two repeats, including verification. Read volume counts decoded appearance payloads in one pass. Filesystem caching affects physical I/O.

To repeat this diagnostic use the maps from the [64-anchor study](BENCHMARKS.md) at the revision above. Call `locate_and_render` once per input, setting both `guided` and `context` to the same Boolean. Test every cold page origin plus five within the prefix, in ascending order. Run false, true, true, false on RGB-D and true, false, false, true on stereo. Verify the map digest before and after and compare every first-pass success with the original support of its extended render. The frozen [context comparison](../scripts/context_study.py) holds search fixed to measure the display effect separately.

### Compression on identical pixels

The [storage experiment](BENCHMARKS.md#isolate-storage-effects-on-the-same-camera-rays) repeated the same 380 guided queries on the four maps above. It reproduced all 357 correct cold views, confirming the original poses and primary pixel digests. Only the displayed representation of the selected page changed. PSNR differences use the intersection of both renders and valid sensor depth on each view. Each view contributed one difference to every comparison.

| Encoding or level | Encoded bytes across views | Original valid pixels retained | Lost | Added | Mean PSNR change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full page | 43,591,768 | 100% | 0 | 0 | Reference |
| Half precision | 27,740,216 | 99.979% | 4,988 | 4,619 | +0.001 dB |
| SPZ | 20,222,738 | 99.990% | 2,321 | 3,331 | −0.007 dB |
| Coarse level | 10,894,862 | 96.892% | 742,765 | 499,956 | −2.689 dB |

The full page covered 23,897,867 valid pixels across these responses. Half precision is the portable choice for smaller pages. Its tiny PSNR change provides little reason to expect a quality gain. SPZ gave the smallest fine payloads and needs a separately built codec. Coarse display trades detail for a smaller payload when queues fill. On KITTI 05 its larger footprints increased conditional coverage from 68.01% to 68.96% while losing 2.26 dB on pixels both modes covered.

These [per-route aggregates](payloads.json) count one encoded level per displayed page. This experiment converted already fused pages. It excludes database overhead, repeated updates, tracking changes and decoder scratch. A byte saving here does not imply an equal change in peak RAM.

## Whole journeys under load

The five 0.2 Hz comparisons below offered one pair every five seconds, in order, to eleven fresh workers on a shared arm64 macOS host. The original Lounge and KITTI 09 tests are also preserved. These tables use the eleven-method reruns and the three additional recordings. All values in the first table except the completion count describe the default balanced method.

| Recording | Methods completing | Tracked / offered | Dropped | Lost | Cold correct / wrong | Online → corrected error, m | p95, s | Peak RSS, MiB | Final map, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lounge | 11/11 | 2999/3000 | 1 | 0 | 17 / 0 | 0.150 → 0.150 | 3.53 | 65.9 | 46.8 |
| KITTI 09 | 11/11 | 1591/1591 | 0 | 0 | 0 / 0 | 28.801 → 28.801 | 3.80 | 51.3 | 43.6 |
| XYZ | 11/11 | 797/797 | 0 | 0 | 10 / 0 | 0.054 → 0.048 | 3.88 | 49.2 | 9.6 |
| Walking RPY | 1/11 | 698/866 | 0 | 168 | 2 / 0 | 0.532 → 0.556 | 2.75 | 55.5 | 8.8 |
| KITTI 05 | 11/11 | 2757/2761 | 4 | 0 | 9 / 0 | 18.347 → 16.474 | 4.47 | 46.3 | 59.5 |

A cold count measures accepted matches to evicted pages. Zero on KITTI 09 means no cold accepts to score. Completion needs at least 90% posed, no gap longer than 5% of offers and a final pose. The walking sequence lost 168 consecutive frames with balanced tracking. Only ORB-SLAM2 completed that cohort.

### Compare the same frames

We compute translation RMSE after independent rigid alignment without fitting scale. We use only source indices tracked by both methods and covered by the reference. The numbers can differ from the full trajectories above. Sparse ORB-SLAM2 ran with the upstream vocabulary, local mapping and loop threads, without an appearance renderer or equivalent memory cap.

| Recording | Shared positions | Balanced, m | ORB-SLAM2, m | ORB-SLAM2 tracked | Tracker peak, MiB | Feeder peak, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lounge | 2994 | 0.150 | 0.029 | 2995/3000 | 238.5 | 43.0 |
| KITTI 09 | 1591 | 28.801 | 5.350 | 1591/1591 | 247.2 | 42.5 |
| XYZ | 795 | 0.054 | 0.013 | 797/797 | 111.5 | 41.2 |
| Walking RPY | 696 | 0.532 | 0.674 | 866/866 | 222.2 | 42.6 |
| KITTI 05 | 2729 | 18.253 | 4.011 | 2733/2761 | 546.0 | 41.5 |

ORB-SLAM2 was more accurate on four of these five comparisons. Its walking path was less accurate on the shared subset but included the entire stretch missed by Return Map. Separate process peaks need not coincide. On KITTI 05 its 2.76 s frame p95 coexisted with 18,455.6 s of total runtime. Subtracting 150.2 s for readiness and 13,800 s between scheduled endpoints leaves 4,505.4 s for other setup, the final work and shutdown. The comparison waited for the closing receipt.

### Repeating KITTI 05

All eleven workers finished both 0.2 Hz trials. The table above keeps the original. A [separate repeat](PROTOCOL.md#independent-rerun-of-the-kitti-05-schedule) started while the first external tracker was closing. On the second run the default tracker dropped no inputs, down from four. Its online error changed from 18.35 to 17.05 m. The order of two alternatives reversed. Filtered color measured 13.89 → 16.92 m across the two runs and distinct anchors measured 18.60 → 14.66 m. ORB-SLAM2 measured 4.01 → 4.33 m, with 27 dropped inputs in the repeat. All values in this paragraph use each method's own tracked positions. With two repetitions under variable load, these observations support no stable ordering of the local variants.

### Deadlines and queue pressure

**None of the 66 ten-hertz runs completed** on the six non-development recordings, including Bedroom. Workers rejected 322,134 of 340,406 offers across methods, from 89.5% to 96.9% per run. Even at 0.2 Hz, the balanced Lounge run exceeded the 100 ms target on 2,953 processed frames. A small trajectory error on the few surviving observations at 10 Hz would be misleading.

The live-worker burst test on TUM at a 48 MiB setting admitted 15 of 64 inputs and refused 49. Its two waiting slots filled. Fourteen frames prioritized tracking, one used coarse pages and none rendered. All admissions drained. Serial submission accepted all 64. Peak RAM was 54.45 MiB in the burst and 52.92 MiB serially. The unpaced Lounge run at a 96 MiB setting reached 101.45 MiB. The default reservation totaled 82.51 MiB. It allowed 12.50 for input and decode, 17.50 for the waiting queue, 16.48 for preprocessing, 2.85 for tracking and keyframes, 0.29 for localization, 1.49 for optimization, 0.52 for resident appearance, 28.37 for rendering and 2.52 for storage I/O, all in MiB before rounding. Runtime and allocator overhead remain measurable. No unbounded writer queue hides outstanding work.

The host was heavily contended. Runtime, admission, which frames enter the geometry, and therefore drift and render quality all vary with load. The numbers describe these executions. Use the per-run load, pressure, rendered frame counts and drop fields when interpreting a difference.

## Tracking choices

On moving-camera TUM Walking RPY, the original even-frame prefix tracked 18 of 216 inputs, created just two pages and never evicted one. It earned no cold score. That failure informed the background-flow repair. The repaired prefix tracked all 216. One accepted neighbor lacked a reference in the fixed 30 ms window and received no credit. On the full 0.2 Hz rerun, tracking rose from 698 to 847 of 866 offers. Online error fell from 0.533 to 0.224 m, or 0.533 to 0.187 m on the 695 shared reference pairs. Peak RSS moved from 57.16 to 57.53 MiB and mean render PSNR fell from 18.79 to 17.86 dB. Unpaced, the same option increased Lounge error from 0.135 to 0.305 m.

Stereo flow uses subpixel disparity only for tracking landmarks and a robust temporal pose fit. It left dense disparity unchanged. On the Karlsruhe development drive, error against the approximate navigation positions fell from 2.125 to 1.690 m. The two later drives gave mixed results.

| Drive | Rate | Shared positions | Balanced → stereo flow error, m | Correct cold accepts | Balanced → stereo flow peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| KITTI 09 | Unpaced | 1,591 | 28.801 → 20.339 | 0 → 0 | 51.14 → 49.67 |
| KITTI 09 | 0.2 Hz | 1,590 | 28.761 → 20.408 | 0 → 0 | 43.06 → 44.30 |
| KITTI 05 | Unpaced | 2,761 | 16.860 → 14.420 | 8 → 16 | 48.45 → 46.72 |
| KITTI 05 | 0.2 Hz | 2,756 | 13.742 → 16.559 | 14 → 16 | 47.38 → 45.06 |

The paced KITTI 05 comparison used 2,758 poses per method with different dropped frames. The higher stereo-flow error persists on their intersection. Both diagnostics use recordings already examined in earlier work.

## Rendering, paging and correction

* **Renderer memory.** The strip renderer reproduced the original RGB, depth, support and uncertainty hashes on two sets of 30 views over three runs per method. Median worker peak fell from 65.13 to 50.61 MiB on Lounge and from 51.02 to 43.70 MiB on KITTI 09. Median CPU time rose from 25.71 to 27.13 ms and from 14.90 to 17.71 ms. These are renderer measurements with a fixed map.
* **Camera queries.** The later strip-based read-only camera renderer and masked error calculation also preserved outputs in 576 responses. With context, median process peaks fell from 63.30 to 56.70 MiB on Lounge, 60.75 to 55.03 on Bedroom, 54.91 to 53.89 on KITTI 09 and 56.92 to 51.42 on KITTI 05. In single-page mode KITTI 09 went the other way, from 53.22 to 55.61 MiB. This compares implementations with the same settings. Switching modes has its own cost.
* **Avoiding redundant loads.** [Replaying each recorded admission schedule](BENCHMARKS.md) with the old and new caches preserved every decision and map payload digest. On Lounge, remembering which resident pages had only a coarse level cut level lookups from 1,345 to 911 and returned payload bytes from 76,305,790 to 69,118,434. On KITTI 09 lookups fell from 621 to 567 and bytes from 42,305,912 to 41,475,412. These are logical reads. This diagnostic does not time the filesystem.
* **Filter and store.** At fixed geometry and support, depth-aware color averaging increased PSNR on 265 of 272 paired views across five recordings. Mean changes were small, +0.055 to +0.105 dB by route. In the eleven-way Lounge comparison, default, half precision and SPZ maps occupied 46.8, 32.8 and 27.5 MiB. Mean PSNR was 23.26, 23.32 and 23.18 dB respectively. Plain paging reached 22.08 and pruning 21.89 dB. Methods had different admissions and support. SPZ tests Niantic's codec on the same tracking pipeline.
* **Move a branch.** A transform-only correction moved 71 of 72 TUM pages and 44 of 45 Karlsruhe pages with a guard against reading appearance. Stored geometry stayed unchanged. Sample and note world positions agreed with the expected movement within 10⁻¹² m. On the unpaced TUM sequence 23 accepted cold loops reduced mean local translation residual from 4.65 to 2.56 cm. Global position error fell from 6.87 to 5.06 cm. On unpaced Lounge the local residual fell from 8.33 to 2.77 cm while global error increased from 13.52 to 13.80 cm.
* **Interrupted writes.** [The forced crash test](ENGINE.md#force-an-interrupted-geometry-update) killed a child after an uncommitted update had changed database bytes. SQLite required writable recovery for both Lounge and KITTI 09. The file after rollback exactly matched the 17-frame state. The 17th input was a duplicate. The 18th committed once and was recognized as a duplicate after reopening. Preserving the rollback journal is essential.

### Check a camera after moving a branch

On private copies, the [reopened camera check](BENCHMARKS.md#color-and-correction-checks) moved 246 of 247 pages on the full Lounge run and 354 of 355 on KITTI 05. SQLite denied access to the geometry, landmarks, signatures, events and annotations during the correction. Neither correction attempted to read them. After reopening, queries of the final page's creation view measured 156,570 and 45,635 pixels respectively. All RGB, depth, uncertainty and support values stayed identical. The corrected camera matrices agreed with the page transforms within 10⁻¹² per entry. This deliberate transform tests consistency. Natural loop accuracy needs an independent reference.

### What survived the interruption

The scheduled Bedroom endurance comparison lasted over 15 hours per worker. On a fresh attempt the host stopped after about five and a half hours. Every log preserved the first 8,009 offers. This is 36.5% of the 21,931-pair route. There are no closing receipts. The launch plan supplied the 0.4 Hz rate, revisions and method labels. The [offline diagnostic](BENCHMARKS.md#interrupted-endurance-logs) rechecked the recording and reference hashes. It uses all 12 logs, excluding up to 50 additional rows per worker to compare identical source indices. This attempt is separate from the longer interrupted map below.

| Tracking comparison on those 8,009 offers | Tracked | Dropped | Cold correct / wrong | p95, s | Largest RAM sample, MiB | Map at cutoff, MiB | Mean PSNR, dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced | 7,785 | 0 | 12 / 0 | 2.42 | 71.7 | 95.4 | 26.73 |
| Distinct | 7,790 | 0 | 15 / 0 | 2.49 | 71.7 | 93.7 | 26.59 |
| Guided | 7,785 | 1 | 15 / 0 | 2.81 | 69.5 | 93.2 | 26.66 |
| Half precision | 7,785 | 0 | 12 / 0 | 2.50 | 69.4 | 68.0 | 26.73 |
| SPZ | 7,785 | 0 | 12 / 0 | 2.56 | 72.5 | 55.1 | 26.67 |
| ORB-SLAM2 | 8,009 | 0 | — | 2.16 | 458.1 | — | — |

On the 7,785 positions with both estimates, ORB-SLAM2 achieved 3.68 cm aligned error and balanced tracking 9.37 cm. The ORB-SLAM2 samples exclude its separate feeder. Balanced tracking evicted 524 pages, exceeded 100 ms on 7,172 admissions and reduced mean local loop residual from 5.99 to 2.21 cm. PSNR is conditional on measured overlap. The observed gains for distinct selection on this prefix come from different streaming maps and do not change the equal-cost retention decision.

These are lower bounds on full-run RAM peaks. The remaining 13,922 scheduled frames are outside the common prefix. They count as neither processed nor dropped. A log ending cannot establish a final database size, shutdown time, corrected trajectory or completed journey. The 10 Hz Bedroom runs above covered the entire offer schedule and all failed the completion rule.

### A recording interrupted during the endurance run

In an earlier attempt both Bedroom cohorts stopped while processing a 21,931-pair sequence. Neither produced a final run receipt. They are excluded from the timed comparison and the 8,009-offer diagnostic. We preserved the last durable observation on the default map, recovered a copy with [the restart check](ENGINE.md#check-an-interrupted-writer), then resumed the importer without pacing. The [restart and correction measurements](interruption.json) are a separate system check.

| Check | Observed outcome |
| --- | --- |
| Reopen | 17,777 durable observations and 1,202 pages. No hot journal was present |
| Verify last receipt | Replaying the last pair preserved every database byte. The next pair relocalized and committed exactly once |
| Continue | All 4,012 remaining pairs processed, 37 without a pose. A second resume processed zero |
| Verify final map | 21,790 different timestamps, 21,529 poses, 261 losses and 46 corrections. The 141 input indices absent from the database get no credit |
| Move a branch | 1,453 of 1,454 pages moved on a private copy. The payload guard recorded no forbidden reads. A deliberately aborted correction rolled back |
| Query after reopening | The camera moved 0.249 m and reproduced all 149,465 measured pixels. The transformed annotation and Gaussian center agreed to within 10⁻¹² m |

This recovered map occupied 262.8 MiB on disk. The correction took 140 ms of CPU time and 5.67 s of elapsed time on the loaded host. The correction check reached 39.5 MiB process memory before the separate camera query. The final position of the last page follows an imposed transform. This demonstrates consistency on a large file, without evaluating trajectory accuracy.

### Sensitivity to reference rounding

The [reference rotation check](BENCHMARKS.md#reference-rotation-check) covered 454 comparisons from the five scored Bedroom groups with eligible saved predictions. Projecting the reference rotations to the nearest rigid rotations changed the reported angle by at most 0.00164° and translation by under 0.00000004 m. No acceptance label or departure-and-return opportunity changed. This test excludes the interrupted logs.

## What remains unverified

The comparisons cover the listed public recordings on one CPU machine. The original primary routes were held out from initial policy selection, with the first Lounge frame used to check projection. Subsequent diagnoses reused these recordings. XYZ, Walking RPY and KITTI 05 tested frozen choices before later repairs. Lounge and Bedroom trajectories are estimates. Some intrinsics are approximate. Stereo depth scores use the same disparity frontend as the mapper. The camera image participates in localization. PSNR here describes measured overlap and does not establish novel-view quality.

Pocket-SLAM, LSG-SLAM, DiskChunGS, RTG-SLAM and SplaTAM have **no measured runs** here. The host lacks the required CUDA environment. See the [upstream comparison inventory](BENCHMARKS.md) for the dependency and licensing boundaries. The independent sparse baseline is ORB-SLAM2. Compact, SPZ, pruning and paging are controlled variants. No ranking against an unrun system follows from these measurements.
