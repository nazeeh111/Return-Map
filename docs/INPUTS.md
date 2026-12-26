# Sensor contract

Use rigidly mounted, calibrated cameras and rectified images. The engine has no device SDK. It consumes timestamped arrays or paired files. Poses map camera coordinates into the world. Camera axes are right, down and forward. All translations, ranges and stereo baselines are in metres. A range value is optical-axis depth, not Euclidean distance along a unit ray. Timestamps increase in seconds within a segment.

## In memory

```python
from returnmap import Camera, Frame, Mapper

camera = Camera(640, 480, 525., 525., 319.5, 239.5)
with Mapper("survey.rmap") as engine:
    receipt = engine.process(Frame(stamp, camera, rgb, depth=depth_m))
    if receipt["pose"] is not None:
        print(receipt["pose"])
```

Here `stamp` is the sensor time, `rgb` is a uint8 array of shape H × W × 3 in RGB order or H × W greyscale, and `depth_m` is a registered H × W float32 array. Invalid, zero, near and far depths remain unmeasured. For stereo pass a positive `baseline` in the camera and use `right=right_image` instead of depth. Rectify and synchronize before ingestion. OpenCV StereoSGBM converts disparity to depth using the working focal length. A narrow baseline, low texture, reflections, moving objects, calibration errors and repetitive structure can all break tracking.

`Live.submit` copies admitted frames before returning. Its worker owns the map. The caller owns each returned Future and must check exceptions. Keep consumer queues bounded too. Do not mutate a frame during submission. `Live.close()` drains accepted work. A completion callback runs on the worker or submitting thread. Keep callbacks short and avoid waiting on the same worker. Calling `close()` from that worker requests a drain. Call from the producer to wait for completion.

`Live.stats()` samples the queue under the same lock as admission and dequeue. It reports `waiting`, `peak_waiting`, `queued_bytes`, `peak_queued_bytes`, `active_bytes` and `peak_input_bytes` for the copied sensor arrays. The last value is the largest sum of active and waiting payloads observed at admission. Caller-owned buffers and retained futures are outside those counters. Process RSS includes runtime memory.

An `accepted` submission has a future. Only a successful call to the mapper increments `completed`. This includes a lost pose or a duplicate receipt. A rejected full-queue offer increments `dropped`. A pending cancellation takes effect when the worker dequeues it. After the producer calls `close()`, `completed + failed + cancelled == accepted` and all queued and active sensor bytes should be zero. Inspect individual futures for the cause of a failure.

After closing the previous worker, use `Live(path, segment=True)` for a new stream on that map. The clock may restart. The first observation must earn a pose from the catalog before fusion can resume. Opening the worker alone adds no receipt. After a restart in the same stream, use `Live(path)` to keep the last committed timestamp and retry its exact input safely.

Counters belong to the current worker. `completed` counts successful submissions, including retries. `committed` counts new receipts. Only those receipts contribute to `pressure`, `lost`, `cold_matches`, `rendered`, `peak_appearance_bytes` and the sampled disk high-water mark. An accepted match still needs an external reference to establish correctness. `mean_latency_ms`, `max_latency_ms` and `deadline_misses` cover every successful submission through worker completion, including admission, copying and queue time. They exclude producer-side decoding and user callbacks. `peak_rss_bytes` is the operating system's high-water mark for the entire process since startup, or null if unavailable. These counters retain no growing history.

## Paired image manifest

The first JSON line is a header. Each next line contains one pair. Paths are relative to the manifest directory and cannot escape it. Intensity and color images can be 8-bit greyscale or three-channel PNG or JPEG. Supply depth as 16-bit unsigned PNG. JPEGs must have a baseline, extended sequential or progressive frame header within the first MiB. Use a positive depth scale in stored units per metre.

```jsonl
{"format":"return-map/1","camera":{"width":640,"height":480,"fx":525.0,"fy":525.0,"cx":319.5,"cy":239.5},"depth_scale":1000}
{"time":0.0,"rgb":"rgb/001.png","depth":"depth/001.png"}
{"time":0.1,"rgb":"rgb/002.png","depth":"depth/002.png"}
```

For stereo include the calibrated baseline and supply a right image per observation.

```jsonl
{"format":"return-map/1","camera":{"width":640,"height":480,"fx":525.0,"fy":525.0,"cx":319.5,"cy":239.5,"baseline":0.12}}
{"time":0.0,"rgb":"left/000.png","right":"right/000.png"}
```

## Native folder readers

* KITTI odometry uses `image_0`, `image_1`, `times.txt` and rectified `P0`, `P1` from `calib.txt`. Choose the sequence folder, for example `sequences/09`.
* Karlsruhe uses `I1_NNNNNN.png`, `I2_NNNNNN.png` in the drive folder. The adjacent `<drive>_calib.txt` supplies `P1_roi` and `P2_roi`. The source clock is nominally 10 Hz. Navigation data is never read by the engine.
* Stanford Lounge uses one-based `color/000001.png` and `depth/000001.png`, a 30 Hz source clock, millimetres and [the supplied camera convention](https://qianyi.info/scenedata.html).
* [Redwood Bedroom](https://www.open3d.org/docs/latest/python_api/open3d.data.BedroomRGBDImages.html) uses zero-based `image/000000.jpg` and `depth/000000.png`. The reader assumes Open3D's [PrimeSense default](https://github.com/isl-org/Open3D/blob/main/cpp/open3d/camera/PinholeCameraIntrinsic.cpp), millimetre depth and a nominal 30 Hz clock. Treat these as assumptions. For a measured camera model or timestamps, supply a manifest.
* TUM RGB-D uses `rgb.txt` and `depth.txt`. Pair each with the first eligible unmatched sample within 20 ms. Use the later timestamp. The CLI assumes a 640 × 480 camera with focal lengths 525 px, center (319.5, 239.5) and 5,000 depth units per metre. For other calibration, use a manifest or pass a Camera to `returnmap.recording.tum`. See the [TUM file formats](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).

## Restart and new segments

Use `return-map replay SOURCE MAP --resume` after interruption. This checks the last committed timestamp, calibration and raw sample digest before consuming the remaining recording. It does not backfill previous dropped frames. Use the original selection and stride. A partial file that lacks the last committed sample is rejected.

Use `return-map locate MAP SOURCE --limit 30` for read-only matching. It returns the first verified pose or exits 1 with a refusal. Use `--segment` on replay, or `Mapper.begin_segment()`, to append input with a fresh clock. A new segment needs a verified match before mapping into an existing world. Unrelated unexplored segments require separate maps.

## Inspect a complete journey

`return-map inspect MAP --summary` and `Store.summary()` scan committed receipts in order, without loading the page catalog or its geometry. Use this for an exact count even when the HTML timeline is sampled. The longest loss run resets at a segment boundary. Peak backlog covers calls that reached the mapper. Rejected offers have no receipt. Read the scheduler trace or live counters for all offers, drops and deadline misses. A duplicate retry does not add a row.

Mean valid input is the fraction of working pixels with a usable sensor range, averaged over all receipts. Mean render coverage uses only frames that requested and received a render. A missing denominator produces JSON null. Pose uncertainty is a heuristic averaged over poses. Do not read it as a calibrated probability. Cold matches count accepted reloaded pages. External reference poses are needed to judge their accuracy.

## Read-only camera view

```python
from returnmap import frames, locate_and_render

frame = next(frames("segment/journey.jsonl"))
reply, image = locate_and_render("survey.rmap", frame, guided=True)
if image is not None:
    colors = image.rgb[image.measured]
    print(reply["page"], reply["fidelity"], len(colors))
else:
    print(reply["status"], reply.get("evidence"))
```

A successful call returns a receipt and a `Render` in working-camera pixels. Arrays are RGB8, positive metric depth, a Boolean `measured` mask and a float uncertainty field. A blank pixel has depth zero and uncertainty one. Sparse maps can localize with a completely blank render. The query uses one committed read transaction. It loads only the verified page's fine level, falling back to its coarse level when necessary. It does not update appearance, tracking state or annotations. The reported fidelity is against the query itself.

Use `return-map locate MAP SOURCE --start 47 --limit 2 --guided --render view.png` to try source indices 47 and 48. The first verified match wins. This writes an RGBA PNG with the measurement mask as alpha. An existing file is never replaced. A refusal exits 1 and writes no image. Without `--render`, ordinary lookup needs only anchors, pose and probe data. Explicit `--refine` also reads the selected appearance for local alignment.

### Additional measured surfaces

Add `--context` to a `locate --render` command, or pass `context=True` to `locate_and_render`. This preserves the accepted pose and every existing pixel. It can supply measured samples visible in a neighboring keyframe. In the PNG, alpha 255 marks the matched page, 160 marks a supplemental sample and zero marks no support. The API supplies `image.supplemental` as a Boolean subset of `image.measured`. Inspect `primary_fidelity`, `supplemental_fidelity` and overall `fidelity` separately. The color and depth of supplementary samples can be less accurate.

Only consecutive page IDs connected by a parent edge qualify. At most two neighboring fine payloads are read, one at a time, within the page quota. Priority uses the distance to the query in metres plus three times the rotation angle in radians. A candidate must overlap at least 32 pixels and 15% of the primary support. At least 70% of that overlap must agree in depth to within 6 cm plus 6% of range for RGB-D or 16% for stereo. Supplemental samples have uncertainty of at least 0.5. They cannot validate another page or change a stored map. An intervening commit interrupts further reads and sets `context_interrupted`. An empty or unverified result loads no neighboring appearance.

The query renderer processes the matched page and additional surfaces in strips up to 80 rows high with a nine-row halo. The result carries one extra Boolean mask per pixel. The stored map and admission budget stay fixed. Extra reads, computation and transient storage can increase latency and process memory.
