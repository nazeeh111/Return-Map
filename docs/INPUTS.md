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

`Live.submit` copies admitted frames before returning. Its worker owns the map. The caller owns each returned Future and must check exceptions. Keep consumer queues bounded too. Do not mutate a frame during submission. `Live.close()` drains accepted work. Do not call it from a completion callback.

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
