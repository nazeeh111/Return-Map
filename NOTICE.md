# Distribution inventory

The [MIT license](LICENSE) covers the original Return Map engine, viewer code, tests, demo generator and benchmark adapters. The station scene is generated from analytic surfaces and procedurally drawn textures. It contains no downloaded recording.

## Included renderers and assets

| Component | Provenance | Terms |
| --- | --- | --- |
| [CPU Gaussian renderer](src/returnmap/appearance.py) | Original NumPy and OpenCV operations | MIT for Return Map code |
| [Viewer rasterizer](src/returnmap/viewer/raster.js) | Original JavaScript projection, accumulation and visibility code | MIT |
| [Station evidence figure](docs/station.png) | [Generated from the synthetic snapshot](examples/preview.cjs) with the included CPU viewer and a local SVG rasterizer | MIT |
| [Viewer controls](src/returnmap/viewer/map.js) | Original browser code, no remote libraries | MIT |
| Public Sans Regular and SemiBold | Unmodified WOFF2 files from [USWDS at e40fcf5](https://github.com/uswds/public-sans/tree/e40fcf567e44b4f5f08a658247663275fa1ad741/fonts/webfonts) | [SIL OFL 1.1](src/returnmap/viewer/OFL.txt), copyright 2015 The Public Sans Project Authors |

The HTML export includes the MIT and font licenses in its help dialog. Font files retain their own terms. See the [publisher's license explanation](https://github.com/uswds/public-sans/blob/e40fcf567e44b4f5f08a658247663275fa1ad741/LICENSE.md).

## Installed separately

Return Map imports [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) and [OpenCV](https://github.com/opencv/opencv/blob/4.12.0/LICENSE). They are dependencies, outside the release archives. NumPy has a BSD-style core license and ships additional notices. OpenCV 4.12 uses Apache 2.0. The [Python wheel project](https://github.com/opencv/opencv-python#licensing) has its own packaging license and third-party binary notices. Check the actual distribution if you bundle dependencies.

## Excluded

The optional comparison driver builds against a separately obtained [ORB-SLAM2](https://github.com/raulmur/ORB_SLAM2/blob/f2e6f51cdc8d067655d90a78c06261378e07e8f3/LICENSE.txt) checkout, including its own third-party components, plus Eigen and OpenCV. That linked executable includes GPL code. No ORB-SLAM2 source, object code, vocabulary or linked executable ships here.

The optional [Niantic SPZ](https://github.com/nianticlabs/spz/blob/2613c8db96cd766349c82295b6cc93b64930ff6e/LICENSE) compression comparison uses a separately built MIT-licensed library and system zlib. Only the original bridge and operator instructions are included. Distributing that linked library would also require its upstream notices.

The upstream [Pocket-SLAM rasterizer](https://github.com/UMN-ZhaoLab/Pocket-SLAM/blob/e3b5ca4e124f74f289402aff134038ada4285542/diff-gaussian-rasterization-w-depth.git/LICENSE.md), [LSG-SLAM rasterizer](https://github.com/lsg-slam/LSG-SLAM/blob/2b8cfdba02d7010ea18a5c02d3fc227253804fee/diff-gaussian-rasterization-w-depth.git/LICENSE.md) and [DiskChunGS third-party Gaussian code](https://github.com/leggedrobotics/DiskChunGS/blob/f179f372bcde0f2f20a9ce8fe4369c045c621b67/LICENSE.md) have component-specific research restrictions. The distribution excludes them. No CUDA extension, shader package, learned model, weights or external benchmark executable is bundled.

No raw sensor recording, private trajectory, real-world map or reference file ships here. [KITTI](https://www.cvlibs.net/datasets/kitti/) is published under CC BY-NC-SA 3.0. For other recordings consult each source in the [benchmark guide](docs/BENCHMARKS.md). The project license does not relicense recordings, external projects or third-party assets.

Run `python scripts/audit.py dist/*.whl dist/*.tar.gz` from a checkout after building to check the inventory and compare archive contents to the reviewed source. This is a scoped distribution check. It cannot determine the licensing history of arbitrary future contributions.
