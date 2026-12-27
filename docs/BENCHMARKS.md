# Reproduce the recorded comparisons

Read the [evaluation protocol](PROTOCOL.md) before interpreting a score. Only runs with actual measurements belong in the results. A paper table, synthetic station replay or locally named control cannot stand in for an unavailable upstream method.

## Generated station

Exercise both recorded import paths using the generated sensor fixture. Each command creates a new directory.

```sh
python scripts/smoke.py work/station
python scripts/smoke.py work/stereo --stereo
node tests/viewer.cjs work/station/portable.html
node examples/render.cjs work/station/portable.html work/orbit.png
node examples/preview.cjs work/station/portable.html work/figure.svg
```

The figure reads the camera matrices, samples and frame evidence from the exported snapshot. It contains no external images or scripts. The repository PNG was rasterized with [resvg 0.51.0](https://github.com/linebender/resvg/releases/tag/v0.51.0). Run `resvg work/figure.svg work/figure.png` for a local copy. Font rendering, calibrated depth and feature selection can vary with the installed libraries.

## Recorded regression

The following regression builds an even-frame prefix from Stanford Lounge. Supply just the extracted recording directory and its estimated trajectory, then a new private directory.

```sh
python scripts/check_recorded.py "$lounge" "$lounge/lounge_trajectory.log" work/check-recorded
```

Each query starts in a new read-only session. Frame 907 is the withheld neighbour of a page created at 906. Frame 2845 is a geographically distant probe whose closest thumbnail identifies that same page. The wrong place must receive no pose or rendered image. Frame 1925 revisits the map after leaving the area. It must recover an evicted page, return a visible surface and meet the relative pose threshold. These indices were selected from previous results, including the same approach used to diagnose the guided search. They test regressions, not generalization. To reuse an existing verified prefix, pass `--catalog PATH/common.rmap`.

The same command also opens a separate backup with `Live(segment=True)`. It submits the lookalike, then the withheld neighbor twice, using a reset camera clock. It closes and reopens the worker to check the duplicate again. Only the first two submissions may add receipts. This intentionally reordered check exercises restart behavior. It is excluded from chronological performance and recall measurements. The original catalog must remain byte-identical.

## Recordings

Inputs are supplied separately under their own terms. [Input hashes](inputs.json) pin exactly what was used. No hosted data is fetched by the mapper or by the evaluation scripts.

| ID | Sensor and reference | Selected files |
| --- | --- | --- |
| `tum` | [TUM Freiburg 1 RPY](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download), RGB-D and motion capture | `rgbd_dataset_freiburg1_rpy`, `groundtruth.txt` |
| `xyz` | [TUM Freiburg 1 XYZ](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/), RGB-D and motion capture | [Recording folder](https://github.com/ijustride/rgbd-vo/tree/e7745076dd0727c46197331acb511f48cbea746e/data), `groundtruth.txt` |
| `walk` | [TUM Freiburg 3 walking RPY](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/), RGB-D and motion capture | [Recording folder](https://github.com/lmaddira/SLAM-project/tree/880928a6860a76ba452e4ef3ea1cacff65af15c1/seq/rgbd_dataset_freiburg3_walking_rpy), `groundtruth.txt` |
| `kitti05` | [KITTI 05](https://www.cvlibs.net/datasets/kitti/eval_odometry.php), greyscale stereo and left-camera trajectory | [Data folder](https://github.com/rotogni/feature-based_stereo_vo/tree/2d52ee0589654b42b23ecf184e4c5806f155fc7a/Datasets/kitti) with `05` and `poses/05.txt` |
| `karlsruhe` | [Karlsruhe stereo sequences](https://www.cvlibs.net/datasets/karlsruhe_sequences/), drive 0019, approximate GPS/IMU positions | `2010_03_09_drive_0019`, sibling calibration file and `insdata.txt` |
| `lounge` | [Zhou and Koltun, Dense Scene Reconstruction with Points of Interest](https://qianyi.info/scenedata.html), RGB-D with estimated poses | [Open3D Lounge archive](https://github.com/isl-org/open3d_downloads/releases/tag/20220301-data), `color`, `depth`, `lounge_trajectory.log` |
| `bedroom` | [Redwood Bedroom](https://www.open3d.org/docs/latest/python_api/open3d.data.BedroomRGBDImages.html), RGB-D, estimated reference | [Open3D data release](https://github.com/isl-org/open3d_downloads/releases/tag/20220301-data), `bedroom01.zip` through `bedroom05.zip`. Use `image`, `depth` and `bedroom.log` |
| `kitti` | [Geiger, Lenz and Urtasun, KITTI](https://www.cvlibs.net/datasets/kitti/eval_odometry.php), rectified greyscale stereo and reference poses | `sequences/09`, `poses/09.txt` |

Bedroom includes frames 000000 through 021930. The reference index is the **first** field of each header. Lounge uses the one-based **third** field instead. Do not pass either reference, a reconstructed mesh or a pose graph to the mapper. The Bedroom camera parameters are assumed as documented in [the sensor contract](INPUTS.md).

The exact recording copies for TUM, Karlsruhe and KITTI were read from public dataset folders at [3842ede](https://github.com/nihalsuri/fast-visual-odometry-rgbd/tree/3842ede851b6e2c69eee81bbd9dd6ec2dbe7b6ad/data), [e71a95f](https://github.com/nsabhari/3D-2D_Stereo_VO/tree/e71a95feb08a41ec94c1fd8132f6d9875153e458/Data%20Set) and [72e4f7b](https://github.com/r-shima/stereo_visual_odometry/tree/72e4f7b72992ea9ef035287399a035424caa402b). Only recordings, calibration, time lists and scorer references are needed. KITTI is subject to [CC BY-NC-SA 3.0](https://www.cvlibs.net/datasets/kitti/). Use the original dataset providers and comply with their terms. No code from those mirrors is required.

## Runs

Use an installed checkout, an empty output directory per run and the sensor root and reference path from the table. For instance, after extracting Lounge, run the following in a POSIX shell.

```sh
route=lounge
source_dir=/path/to/lounge
reference="$source_dir/lounge_trajectory.log"
python scripts/identify_inputs.py "$route" "$source_dir" "$reference"
for policy in balanced distinct paging prune sparse compact
do
  python scripts/measure.py "$route" "$source_dir" "work/$route-$policy" --method "$policy" --hz 10
done
python scripts/score.py "$route" "$reference" work/lounge-{balanced,distinct,paging,prune,sparse,compact} --output work/lounge.json
python scripts/retention.py "$route" "$source_dir" "$reference" work/lounge-anchors --stop 1500
```

The group runner performs the same measurement and scoring steps with one child process per method. It refuses to reuse an output directory. Add `--parallel` for simultaneous processes, as in the published cohorts. For a short setup test add `--limit 20`. A short test must report incomplete.

```sh
python scripts/compare.py "$route" "$source_dir" "$reference" work/group \
  --hz 0.2 --parallel --methods balanced distinct compact paging prune sparse
```

After building the optional drivers, include `orb2` and `spz` in that list and pass `--orb-dir work/orb-build --spz-lib "$lib"`. Methods may contend with each other and the host. Each starts its own clock after initialization. Rates and index sets are matched, while scheduling noise and start times can differ.

The brace expansion in the individual example requires Bash or Zsh. Use the same options for every method. `measure.py` writes an event trace, run metadata and, for the built-in methods, a map. Sensor file hashing occurs after the timed interval. The scorer rejects a mismatched input or reference digest. A prefix or stride experiment cannot qualify as a full journey. An unpaced run uses `--hz 0`. Processing time is sensitive to hardware, file caches and unrelated load. The trace and map can reveal the private route. Keep both out of version control.

`retention.py` changes only the selected descriptors and coordinates on a common set of pages. The experiment measures each policy in its own process and reports retrieval through pose verification separately from the cost through a successful single-page render. Use the same prefix and odd offset per policy. Prescribed development prefixes are 360 TUM and 186 Karlsruhe inputs. Confirmation prefixes are 1,500 Lounge and 796 KITTI inputs. Add `--anchors 64 --delta 5` with a fresh output directory to reproduce the sensitivity check. Only the scorer sees the reference. The input and reference digests are both checked after generating predictions.

For the supplementary paired alignment, give the scorer the unchanged `common.rmap` made by the corresponding retention run. It verifies the prefix receipts and saves both sets of predictions before reading the reference.

```sh
python scripts/align_returns.py "$route" "$source_dir" "$reference" \
  work/lounge-anchors/common.rmap work/lounge-alignment
```

Pass `--delta 5` with the 64-anchor map for the stress condition. The next-neighbour condition uses the default offset of one.

To count later observations after a spatial departure, use the existing predictions. This command does no new tracking. A location with no eligible return supplies no recall estimate.

```sh
python scripts/delayed.py work/lounge-anchors "$source_dir" "$reference" --output work/lounge-delayed.json
```

### Additional checks

The guided-recovery study compares later predictions on the **same map**. Use the 240-slot maps, or omit `--catalog` to build the balanced prefix from the recording. Use a fresh directory per route. The KITTI diagnostic reprojects stereo SIFT tracks for the original two accepted later poses and adjacent controls.

```sh
python scripts/recovery.py lounge "$source_dir" "$reference" work/lounge-recovery --catalog work/lounge-anchors/common.rmap
python scripts/recovery.py kitti "$kitti09" "$poses09" work/kitti-recovery --catalog work/kitti-anchors/common.rmap
python scripts/recovery.py bedroom "$bedroom" "$bedroom/bedroom.log" work/bedroom-recovery
python scripts/check_pairs.py "$kitti09" "$poses09" work/kitti-anchors --output work/kitti-check.json
```

Use `--method guided` or `--method refined` with `measure.py` to test the streaming variants. Their effects depend on how often the tracker is lost with an empty backlog. The long Bedroom condition uses `--hz 0.4` and the same 10 Hz stress test. All long runs use the full stream.

### Small anchor quotas

Use the balanced `common.rmap` from the corresponding 64-anchor run. For Bedroom, XYZ, walking RPY and KITTI 05 omit `--catalog` to build the prefix. The three independent workers share a read-only map. The mutual control disables just the additional projection step inside its own process.

```sh
python scripts/limited.py "$route" "$source_dir" "$reference" "work/limited-$route" \
  --catalog "work/ret-$route-hard/common.rmap"
```

The frozen walking RPY run had no cold page and stopped before querying. Keep the emitted `common.rmap`. From the release checkout run the following to verify each recorded pair, account for the loss and explicitly report zero queries. A partial map or any observed eviction makes this check fail.

```sh
python scripts/limited.py walk "$walk" "$walk/groundtruth.txt" work/results/limited-walk --check-empty
```

### Moving foreground

The original walking RPY failure is a separate result. Reproduce the diagnostic journey comparisons at revision `40ddbef` in fresh directories. Use the scoring repair revision listed in the study for the limited search, which accounts for missing reference timestamps. Both journey workers use the 240-anchor budget. Only the second enables the RGB-D background fit. Replace `walk` and the paths in the unpaced command with `tum`, `xyz` and `lounge` for the controls. The limited search reads the repaired 64-anchor prefix. No worker receives the pose reference while tracking or querying.

```sh
python scripts/compare.py walk "$walk" "$walk/groundtruth.txt" work/results/walk-background --hz 0 --parallel --methods balanced background
python scripts/compare.py walk "$walk" "$walk/groundtruth.txt" work/results/walk-paced --hz 0.2 --parallel --methods balanced background
python scripts/limited.py walk "$walk" "$walk/groundtruth.txt" work/results/limited-walk-repair --background-flow
```

Motion warnings count uncertain but posed frames. Inspect the trajectory error and the measured coverage with that count. A warning prevents geometry updates and loop proposals. These runs cannot establish performance across other moving scenes.

### Adjacent page support

At the measured context revision, pass the same 64-anchor `common.rmap` used by the limited search. Use the repaired map only for walking RPY. Each process reads sensor frames with no prior camera state. The scorer compares every original supported pixel by digest, including range and uncertainty, checks matching poses and unchanged maps, then evaluates the new region.

```sh
python scripts/context_study.py lounge "$lounge" "$lounge/lounge_trajectory.log" \
  work/results/ret-lounge-hard/common.rmap work/results/context-lounge
```

Use the corresponding `ret-ROUTE-hard` map for TUM RPY, Karlsruhe and KITTI 09. The other maps come from `limited-ROUTE` or `limited-walk-repair`. The two timed query processes write private JSONL predictions. Only their aggregate measurements can go in the public bundle.

### Camera query memory

Use two trusted clean checkouts. The probe compares 12 predetermined queries in both modes and runs each condition three times. Its time excludes hashing outputs. The worker peak includes that check. These probes are independent of the clock used for the journey comparisons.

```sh
git worktree add --detach work/camera-before 2d96e3c
git worktree add --detach work/camera-after 4ec865d
python scripts/profile_queries.py compare lounge work/results/ret-lounge-hard/common.rmap "$lounge" \
  work/camera-before work/camera-after work/results/query-lounge/scores.json
```

For Bedroom, KITTI 09 and KITTI 05 replace the route, data directory and map with those used for their matching context checks. This check compares pixels, support, uncertainty and decisions. Whole-image PSNR and depth RMSE can differ in their final digits because the revised code uses masked reductions.

### Stereo flow

At revision `03c2a5e`, run both tracking methods on each complete stereo recording. Use the unpaced command on Karlsruhe and both KITTI sequences, then the fixed rate on both KITTI sequences. Use new paths for each.

```sh
python scripts/compare.py kitti "$kitti09" "$poses09" work/results/kitti-stereo --hz 0 --parallel --methods balanced stereo-flow
python scripts/compare.py kitti "$kitti09" "$poses09" work/results/kitti-stereo-paced --hz 0.2 --parallel --methods balanced stereo-flow
```

### Reproduce a renderer memory check

Use a trusted unpaced balanced map and its original input directory. This compares numerical outputs, including unknown regions, in a fresh process. Run the same script with the indicated version of Return Map installed in each environment.

```sh
python scripts/profile_render.py work/lounge-unpaced/balanced/map.rmap "$lounge"
```

Three camera positions each generate ten views. The first position loads one page and the others load the preceding two pages as well. The digest covers RGB, depth, uncertainty and the measured-pixel mask of each render. Timing covers rendering alone. Whole-process RSS includes opening the map and decoding the first observation for calibration. The earlier full-canvas renderer is in [c0fa3df](https://github.com/nazeeh111/Return-Map/commit/c0fa3df45ae17fd09f8dc0d5f4afad5e332d7f23).

For the matched comparison use two clean, trusted source checkouts with the same interpreter and dependencies. The harness checks the engine revisions and the outputs, and runs in both orders. Replace `lounge` with `kitti` for KITTI 09. It takes an unpaced balanced map and the corresponding sensor root.

```sh
git worktree add --detach work/old-renderer c0fa3df
git worktree add --detach work/new-renderer 96846b3
mkdir work/results/render-lounge
python scripts/compare_render.py work/old-renderer work/new-renderer \
  work/results/lounge-unpaced/balanced/map.rmap "$lounge" work/results/render-lounge/scores.json
```

### Replay cache pressure

To isolate repeated reads after a coarse admission, keep the accepted indices and pressure levels from an original balanced 0.2 Hz run. Use a trusted pre-change checkout at `4ec865d` and the updated source. The following commands use different new output directories.

```sh
PYTHONPATH=work/camera-after/src python scripts/check_paging.py lounge "$lounge" work/results/lounge-low/balanced work/old-cache
PYTHONPATH=src python scripts/check_paging.py lounge "$lounge" work/results/lounge-low/balanced work/new-cache
```

Replace `lounge` and the input path with `kitti` and the KITTI 09 folder for the other drive. Compare `decisions_sha256` and `map_payload_sha256` across the two reports first. The digests cover decisions, poses, residency, render scores and stored map payloads. The diagnostic counts logical appearance reads and bytes returned to the mapper. Filesystem caching can change physical I/O. This replay has no wall-clock admission and cannot establish a latency improvement. Regenerating the original timed run on another host can produce a different admission schedule.

## External sparse baseline

The [ORB-SLAM2](https://github.com/raulmur/ORB_SLAM2) headless driver is for an independent checkout. The executable remains local. It uses the upstream tracker, mapping, loop detection and vocabulary. The adapter disables the display, supplies compatibility includes for OpenCV 4 and modern C++, and sends a single pair per request. It receives the upstream tracking state and online pose. A lost-state matrix receives no pose credit.

```sh
git clone https://github.com/raulmur/ORB_SLAM2.git work/orb2
git -C work/orb2 checkout f2e6f51cdc8d067655d90a78c06261378e07e8f3
git clone https://github.com/eigenteam/eigen-git-mirror.git work/eigen
git -C work/eigen checkout cf794d3b741a6278df169e58461f8529f43bce5d
cmake -S scripts/orb2 -B work/orb-build -DCMAKE_BUILD_TYPE=Release \
  -DORB2="$PWD/work/orb2" -DEIGEN="$PWD/work/eigen"
cmake --build work/orb-build --parallel 2
tar -xzf work/orb2/Vocabulary/ORBvoc.txt.tar.gz -C work/orb-build ORBvoc.txt
python scripts/measure.py "$route" "$source_dir" "work/$route-orb2" --method orb2 --hz 10
```

Use a C++14 compiler, POSIX, CMake 3.18+ and OpenCV 4 development files with core, features2d, imgcodecs, imgproc and calib3d. The Python wheel alone does not supply CMake metadata. Add `-DOpenCV_DIR=...` for a nonstandard location. Record initialization separately. The upstream mapper can continue work on its own threads. Frame latency ends at the tracking reply. Shutdown and initialization are included in whole-run time. There is no equivalent persistent dense map in this driver.

## Color and correction checks

The color test rebuilds both prefixes independently, checks that the geometry is identical after excluding RGB, then scores the same queries and visibility masks. The correction test works only on a new copy. It aborts the first correction, verifies rollback and repeats it while SQLite denies access to appearance, anchors, signatures, receipts and annotations. After reopening the copy it compares a stored Gaussian center, a note and the affected trajectory frame against the requested transform. This controlled transform is separate from any automatically detected loop.

```sh
python scripts/color_study.py "$route" "$source_dir" "$reference" "work/color-$route"
python scripts/check_correction.py "work/$route-balanced/map.rmap" "work/correction-$route"
```

The correction check requires a dense map with at least three pages. Use `--method filtered` with the timed runner to enable prefiltering with the balanced policy.

To verify a reloaded camera too, add `--recording "$source_dir"` to the correction command. Use a new output directory and the recording with its original clock. The check finds the final page's creation frame by timestamp and sensor fingerprint. It makes two independent guided queries on the closed maps. The corrected world pose must follow the page transform. The matched page's RGB, depth, uncertainty and support hashes must stay identical. This is a self-query of a stored view, separate from withheld-view recovery. Use only the aggregate checks when sharing results.

## Live worker memory and backpressure

For the first 64 pairs of TUM or Karlsruhe run the following in a separate process per configuration. Both modes use the actual reader and `Live.submit`, copy accepted inputs and request rendering on each accepted frame. Serial waits for every result. Burst submits as soon as the next pair decodes. It can drop input.

```sh
for memory in 48 96
do
  for mode in serial burst
  do
    python scripts/profile_live.py "$route" "$source_dir" "work/live-$route-$memory-$mode" \
      --memory-mib "$memory" --mode "$mode"
  done
done
```

This is a worker stress test. There is no fixed arrival clock. Output includes time from start of decode to callback, the measured peak waiting and active sensor bytes, the planned reservations and whole-process peak RSS. A fitted reservation can be less than the resident size. Retaining additional consumer results would add memory.

## Compact Gaussian storage with SPZ

The supplementary `spz` run uses the upstream [Niantic SPZ v2.0.9 CPU codec](https://github.com/nianticlabs/spz/tree/2613c8db96cd766349c82295b6cc93b64930ff6e). It runs the same balanced tracker, resident geometry, update rule, renderer and admission policy. Only the disk encoding changes. This isolates one published Gaussian compression method. It does not evaluate a second tracker. The separate `compact` control changes both the on-disk and resident precision.

Build the optional bridge locally with a C++17 compiler and zlib. The checkout and executable stay outside the package.

```sh
git clone --depth 1 --branch v2.0.9 https://github.com/nianticlabs/spz.git work/spz
test "$(git -C work/spz rev-parse HEAD)" = 2613c8db96cd766349c82295b6cc93b64930ff6e
spz=work/spz/src/cc
lib=work/spz-control.so
c++ -std=c++17 -O3 -fPIC -shared -I"$spz" scripts/spz_control.cc \
  "$spz/load-spz.cc" "$spz/splat-types.cc" "$spz/splat-c-types.cc" -lz -o "$lib"
python -m pytest tests/test_codec.py --spz-lib "$lib"
python scripts/measure.py "$route" "$source_dir" "work/$route-spz" --method spz --spz-lib "$lib" --hz 10
python scripts/score.py "$route" "$reference" "work/$route-spz" --spz-lib "$lib" --output "work/$route-spz.json"
```

Use only a trusted bridge you built yourself. The scorer checks its binary digest against the timed run. The adapter converts local right-down-forward coordinates, log scale, opacity logits and degree-zero color, and uses an identity quaternion for each isotropic Gaussian. Observation and conflict counts are preserved in two additional bytes per sample. Storage metrics include that stream. The codec reserves 2 MiB plus 512 bytes per splat of staging and native scratch against the same working limit. RSS is measured independently. The `map.spzdb` benchmark file has its own application identifier, requires the bridge and cannot be mistaken for a portable Return Map. Only use locally produced measurement files.

### Isolate storage effects on the same camera rays

The [four recorded comparisons](payloads.json) used revision `0e8b6e2`. Use the 64-slot catalog from the limited search experiment and the matching private context study directory. This supplementary calculation scores the returned page alone. It checks the input identity and every prefix receipt, repeats the offset-five queries, and requires the original poses, page choices and primary pixel digests. Every accepted cold result in these four cohorts has a reference and passed the pose check.

```sh
python scripts/compare_payloads.py lounge "$lounge" work/results/ret-lounge-hard/common.rmap \
  work/results/context-lounge --spz-lib "$lib"
```

Use the corresponding recording and context directory on each route. Use `ret-kitti-hard` for KITTI 09 and `limited-kitti05` and `limited-bedroom` for the other two catalogs. Omit `--spz-lib` for half precision and coarse levels alone.

The full, fused payload is converted once per query. Half precision quantizes position and scale. The coarse option loads the existing lower-resolution level. SPZ round-trips a fine page through the reference bridge. Each comparison uses only valid input rays measured by both renders. Report mean per-view changes relative to full precision on that intersection. Also report the number of lost and added pixels against the full page. A blank intersection contributes no fidelity score. Bytes count a single retrieved level per response, including the SPZ side stream. These values isolate display effects and exclude SQLite overhead, repeated fusion, independent tracking and serving latency.

## GPU systems

No CUDA-capable device or NVIDIA toolchain was available on the Apple Silicon evaluation host. None of these projects' numbers are imported. Their native pipelines and hardware requirements prevent a like-for-like run here.

| Reference | Checked source and outstanding requirement |
| --- | --- |
| [Pocket-SLAM](https://github.com/UMN-ZhaoLab/Pocket-SLAM/tree/e3b5ca4e124f74f289402aff134038ada4285542) | CUDA 11.6 setup, research-licensed depth rasterizer, learned features and stereo weights. Separate preprocessing and pose refinement would need timing and causal controls |
| [LSG-SLAM](https://github.com/lsg-slam/LSG-SLAM/tree/2b8cfdba02d7010ea18a5c02d3fc227253804fee) | CUDA extension, depth and global-feature preprocessing, separate pose graph and structure refinement |
| [DiskChunGS](https://github.com/leggedrobotics/DiskChunGS/tree/f179f372bcde0f2f20a9ce8fe4369c045c621b67) | NVIDIA container, third-party rasterizer terms and stereo color data for the documented KITTI path |
| [RTG-SLAM](https://github.com/MisEty/RTG-SLAM/tree/49dada148551961e2dee38040a4f760fa1b0f01d) | Compact RGB-D Gaussian system with CUDA utilities, modified ORB bindings and a separate PyTorch environment |
| [SplaTAM](https://github.com/spla-tam/SplaTAM/tree/da6bbcd24c248dc884ac7f49d62e91b841b26ccc) | CUDA/PyTorch and depth rasterization extension |

Future comparisons need a common supported sensor representation, a matched acquisition schedule, wall-clock preprocessing and all worker queues, GPU high-water measurements across processes, cold-page evidence, and separate online and post-refinement scores. No equivalent result can be inferred from a local policy name.

## Collecting the study

`scripts/study.py` records the experiment IDs, expected revision, methods and rates in `inventory()`. Keep each run in the matching subdirectory under an experiment root. Use `scores.json` for each group. For anchors keep the later-probe diagnostic as `delayed.json` in the same directory, except for Karlsruhe. The stereo diagnostic goes in `ret-kitti/check-pairs.json`. These extra files come from the scorer. Do not include raw frames, map files or logs in a public results bundle.

| Subdirectories | What to reproduce |
| --- | --- |
| `dev-tum-full`, `dev-karlsruhe-full` | Unpaced balanced development checks |
| `dev-tum-stress` | First TUM stress comparison |
| `lounge-low`, `kitti-low` | Initial six local controls and ORB-SLAM2 at 0.2 Hz |
| `lounge-codec-low`, `kitti-codec-low` | Paired balanced and SPZ storage checks at 0.2 Hz |
| `lounge-final`, `kitti-final` | All eleven configurations at 0.2 Hz, including the subsequent repairs |
| `lounge-fast`, `kitti-fast`, `bedroom-fast` | All eleven configurations at 10 Hz |
| `lounge-unpaced`, `kitti-unpaced` | Continuity without deadline admission, balanced and guided |
| `render-lounge`, `render-kitti` | Renderer comparison on each unpaced balanced map |
| `bedroom-long`, `bedroom-color` | 0.4 Hz endurance comparison and a simultaneous balanced and filtered pair. Both interrupted |
| `ret-ROUTE`, `align-ROUTE` | Primary anchor and direct alignment checks. Append `-dev2` for TUM and Karlsruhe |
| `ret-ROUTE-hard`, `align-ROUTE-hard` | 64 anchors, offset five. Use the same map per pair |
| `recovery-ROUTE` | Later-probe guided comparison on Lounge, KITTI and Bedroom |
| `color-ROUTE` | Matched color study on all five recordings |
| `limited-ROUTE` | Three searches on the same 64-anchor map, eight recordings |
| `live-ROUTE-MEMORY-MODE` | TUM and Karlsruhe live workers at 48 and 96 MiB in serial and burst modes |
| `check-ROUTE` | Correction and rollback on the unpaced development maps |
| `restart-lounge`, `restart-kitti` | [Recover an interrupted geometry update](ENGINE.md#force-an-interrupted-geometry-update) using the named recording |
| `xyz-extra`, `walk-extra`, `kitti05-extra` | Additional fixed 0.2 Hz trials with all eleven settings |
| `kitti05-repeat` | Same revision, methods and 0.2 Hz command as `kitti05-extra`, with a fresh output directory and fresh workers. Separate from the primary comparison |
| `xyz-fast`, `walk-fast`, `kitti05-fast` | The same additional recordings at 10 Hz |
| `walk-paced`, `ROUTE-background` | Moving foreground check at 0.2 Hz on walking RPY and unpaced on four RGB-D routes |
| `limited-walk-repair` | Three searches on the repaired walking RPY prefix |
| `context-ROUTE` | Same-map measured coverage on each of eight prefixes |
| `query-ROUTE` | Read-only camera memory and output checks on four 64-anchor catalogs |
| `ROUTE-stereo`, `ROUTE-stereo-paced` | Unpaced on three drives, then 0.2 Hz on the two KITTI routes |

Each group in the published JSON identifies its measured revision. The stereo consistency check, the two correction checks and the failed walking prefix originally emitted no Git revision. They have `revision: null` with the reproducer linked as `script_revision`. The correction checks operate on copies of the corresponding unpaced maps. The worker study predates the separate failed and cancelled counters. It counted successful callbacks and compared them with the committed row count. Both the timing sample counts and pressure counts must match all admissions.

The development anchor pilots lacked a source digest. Recreate the recorded development and confirmation retention runs using [1f02ab0](https://github.com/nazeeh111/Return-Map/commit/1f02ab087acd50a552fb7128ed52a34cf28fcb49) with its own `src` directory on the Python path. Use the release version of both the package and the script for `delayed.py`. The timed journey processes report a null reference digest because only the separate offline scorer receives and hashes the pose file.

### Reference rotation check

The original scorer used the text matrices as distributed. Some estimated rotations include a small stretch, which can bias a small angle computed from the rotation trace. The release scorer projects near-rigid reference rotations onto SO(3) with an SVD before taking an inverse. It preserves translations and rejects reflections and large deformations. The original measurements retain their recorded scorer version. To quantify the effect on accepted poses and return opportunities, use the original maps and prediction files in the same experiment tree.

```sh
python scripts/check_rotations.py work/results lounge "$lounge/lounge_trajectory.log"
python scripts/check_rotations.py work/results bedroom "$bedroom/bedroom.log" --partial
python scripts/check_rotations.py work/results kitti "$poses09"
python scripts/check_rotations.py work/results kitti05 "$poses05"
```

Comparisons count predictions, including repeated estimates of the same input by different methods. The sensitivity check covers cold journey matches and accepted independent queries. It does not estimate reference accuracy. ATE compares positions, which are unchanged.

### Interrupted endurance logs

A normal collection requires all 93 planned groups, including complete 0.4 Hz Bedroom receipts. In this release the [scored checkpoint](trials.json) preserves 91 groups. The [release measurements](results.json) use a distinct schema with the same 91 groups plus two named interruptions. You can verify these aggregates without any sensor download.

```sh
python scripts/study.py --verify docs/trials.json --partial
python scripts/study.py --verify docs/results.json
python scripts/report.py docs/results.json results.html
node tests/report.cjs results.html
```

The interruption diagnostic reads the ten logs under `bedroom-long/METHOD/trace.jsonl` and two under `bedroom-color/METHOD/trace.jsonl`. The original input, reference and traces are private to the measurement workspace. Run this only after the workers have stopped. Use a fresh output path.

```sh
python scripts/endurance.py work/results "$bedroom" "$bedroom/bedroom.log" work/prefix.json
```

The diagnostic verifies both input hashes, uses the shortest log length, sorts queued refusals by offer index and checks all indices and acquisition times. It checks log digests before and after scoring. An incomplete JSON line, duplicate offer, missing interior offer, mixed timing or a closing receipt stops the check. Unread data after the prefix earns no score. It does not open, repair or edit any database. For the original logs only, add `--checkpoint docs/trials.json` and choose a fresh filename to reconstruct the release study. The exception pins the entire diagnostic, including all 12 trace hashes. A different interrupted run can be analyzed independently. Its timing and host interruption cannot be reproduced by replaying the recording.

### Rebuild the collection

Use isolated processes for measurements. Set `VECLIB_MAXIMUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before starting Python. For an exact historical reconstruction, use a separate source checkout for each listed revision. The earliest measurement revisions predate the group launcher. Use their individual `measure.py` workers in parallel and call the same revision's `score.py` once all workers have exited. Generate the later-probe diagnostic and the report using the release checkout. The validator checks the recorded source revisions and rejects incomplete or inconsistent collections. Retained-byte equality is a check on map representation. Process peaks include transient work and can vary even for identical storage.

```sh
python scripts/study.py --from-runs work/results --out work/local-study.json
python scripts/report.py work/local-study.json work/local-study.html
node tests/report.cjs work/local-study.html
```

For the additional matched-pose tables, append `--reference ROUTE FILE` once per recording to the collection command. For example, `--reference lounge "$lounge/lounge_trajectory.log" --reference kitti "$poses09"` adds the Lounge and KITTI 09 tables. The distributed study includes all eight routes. Only the offline collector receives these paths. It rechecks the reference digest, timestamps, scored counts and original error of each online path before comparing shared indices. The intersection differs for each row. Each trajectory gets an independent rigid alignment without scale adjustment. Fewer than three shared observations have no reported error. A poor tracking result can have a low error on the few remaining observations.

For local exploration of a subset of the experiment IDs, add `--partial` to both Python commands. The release verifier rejects a partial preview. Only the exact documented interruption record can account for the two missing endurance groups. For a new experiment with a different revision or schedule, use the individual JSON reports directly. They cannot verify as the original study.

## Working in batches

You can finish a study without keeping the raw inputs and databases of all routes on one disk. Complete each group before creating an aggregate. Include each route's reference when collecting its journey comparisons. In this example the first directory contains fully scored Lounge and KITTI 09 groups. The second contains only additional Bedroom groups.

```sh
python scripts/study.py --from-runs work/first --partial --out work/first.json \
  --reference lounge "$lounge/lounge_trajectory.log" --reference kitti "$poses09"
python scripts/study.py --verify work/first.json --partial
python scripts/study.py --from-runs work/second --extend work/first.json --partial \
  --reference bedroom "$bedroom/bedroom.log" --out work/combined.json
```

Continue with fresh directories. Omit `--partial` on the final merge to require the entire plan. The collector validates both inputs, rejects repeated group names, restores the plan's ordering and checks links across batches. A checkpoint preserves summaries. It cannot restore individual predictions, replay interrupted measurements, regenerate a renderer study without its map or reconstruct missing common-frame errors. Keep the needed private evidence until those checks pass. To verify a backup, compare its digest and run the validator on a separately restored copy before retiring intermediate files.
